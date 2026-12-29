"""Option diagnostics for evaluation and per-step clipped gradient norms."""
from collections import Counter, defaultdict
import codecs
from contextlib import contextmanager
from dataclasses import replace
import math

import torch
from torch.nn import functional as F

from ..model.block_options import BlockMemory
from ..patching.entropy_predictors import PredictorLinear
from ..patching.patching import PREDICTIVE_FORK_THRESHOLD, patch_ends, predictive_fork_scores
from ..model.quantization import ternary_scale, ternary_values
from .gradient_diagnostics import gradient_report


class Moments:
    def __init__(self):
        self.n = 0
        self.total = self.squares = 0.0
        self.low = float("inf")
        self.high = -float("inf")

    def add(self, value):
        v = value.detach().float().reshape(-1)
        if not v.numel():
            return
        self.n += v.numel()
        self.total += v.sum(dtype=torch.float64).item()
        self.squares += v.square().sum(dtype=torch.float64).item()
        self.low = min(self.low, v.min().item())
        self.high = max(self.high, v.max().item())

    def report(self):
        if not self.n:
            return None
        return dict(count=self.n, mean=self.total / self.n,
                    rms=math.sqrt(max(0, self.squares / self.n)), min=self.low, max=self.high)


class Diagnostics:
    def __init__(self, model):
        self.model = model
        self.values = defaultdict(Moments)
        self.patch_lengths = Counter()
        self.patch_tail_bytes = self.patch_bytes = self.documents = 0
        self.block_calls = Counter()
        self.recurrent_calls = Counter()
        self.output_error = defaultdict(lambda: [0.0, 0.0, 0])
        self.fork_triggered_bytes = 0
        self.fork_at_character_end = 0
        self.fork_inside_character = 0
        self.fork_added_boundaries = 0
        self.fork_score_histogram = Counter()
        self.fork_observed_bytes = 0
        self.surprisal_entropy_thresholds = Counter()

    def patches(self, values, ends, model):
        self.documents += 1
        start = 0
        for end in ends:
            self.patch_lengths[end - start + 1] += 1
            start = end + 1
        self.patch_tail_bytes += len(values) - start
        self.patch_bytes += start
        if model.config.patching == "predicted" and model.predictive_entropy is not None:
            table = model.predictive_entropy.detach().cpu().numpy()
            first = model.first_entropy.detach().cpu().numpy()
            self.values["patch/predicted_entropy_bits"].add(torch.tensor(
                [first[values[0]], *(table[(values[i-1] << 8) | values[i]] for i in range(1, len(values)))]))
        if model.config.predictive_rule == "global_fork":
            fork = model.predictive_fork.detach().cpu().numpy()
            first_fork = model.first_fork.detach().cpu().numpy()
            scores = predictive_fork_scores(values, fork, first_fork)
            score_tensor = torch.tensor(scores, dtype=torch.float32)
            self.values["patch/predictive_fork_score"].add(score_tensor)
            for score in scores:
                bucket = min(9, max(0, int(score * 10)))
                self.fork_score_histogram[bucket] += 1
            self.fork_observed_bytes += len(scores)
            decoder = codecs.getincrementaldecoder("utf-8")("strict")
            character_ends = [bool(decoder.decode(bytes((value,)), final=False)) for value in values]
            triggered = [score >= PREDICTIVE_FORK_THRESHOLD for score in scores]
            self.fork_triggered_bytes += int(sum(triggered))
            self.fork_at_character_end += int(sum(
                flag and end for flag, end in zip(triggered, character_ends)))
            self.fork_inside_character += int(sum(
                flag and not end for flag, end in zip(triggered, character_ends)))
            base_ends = patch_ends(
                values, replace(model.config, predictive_rule="global"),
                predictive_entropy=model.predictive_entropy.detach().cpu().numpy(),
                first_entropy=model.first_entropy.detach().cpu().numpy())
            self.fork_added_boundaries += len(set(ends) - set(base_ends))

    def block_hook(self, name):
        def hook(module, inputs, output):
            x = inputs[0].detach()
            y = output.detach()
            self.block_calls[name] += 1
            for key, value in (("input", x), ("output", y), ("residual", y - x)):
                self.values[f"block/{name}/{key}"].add(value)
        return hook

    def router_hook(self, name):
        def hook(module, inputs, output):
            self.values[f"router/{name}/probability"].add(output.detach().sigmoid())
        return hook

    def linear_output_hook(self, name):
        """Compare a quantized predictor linear's output with its FP reference."""
        def hook(module, inputs, output):
            x = inputs[0].detach().float()
            reference = F.linear(x, module.weight.detach().float(),
                                 None if module.bias is None else module.bias.detach().float())
            actual = output.detach().float()
            stats = self.output_error[name]
            stats[0] += (actual - reference).square().sum(dtype=torch.float64).item()
            stats[1] += reference.square().sum(dtype=torch.float64).item()
            stats[2] += actual.numel()
        return hook

    def predictions(self, values, logits):
        """Record realized-byte surprisal relative to the model's predictive entropy."""
        if len(values) < 2:
            return
        log_probs = logits[:-1].detach().float().log_softmax(dim=-1)
        target_values = values[1:]
        if isinstance(target_values, (bytes, bytearray, memoryview)):
            target_values = list(target_values)
        targets = torch.as_tensor(target_values, device=logits.device, dtype=torch.long)
        surprisal = -log_probs.gather(-1, targets[:, None]).squeeze(-1) / math.log(2)
        probabilities = log_probs.exp()
        entropy = -(probabilities * log_probs).sum(dim=-1) / math.log(2)
        ratio = surprisal / entropy.clamp_min(1e-8)
        self.values["prediction/surprisal_bits"].add(surprisal)
        self.values["prediction/entropy_bits"].add(entropy)
        self.values["prediction/surprisal_entropy_ratio"].add(ratio)
        self.surprisal_entropy_thresholds[">1"] += int((ratio > 1).sum().item())
        self.surprisal_entropy_thresholds[">2"] += int((ratio > 2).sum().item())
        self.surprisal_entropy_thresholds[">4"] += int((ratio > 4).sum().item())

    def recurrent_hook(self, name):
        def hook(x, retention, readout, extra):
            self.recurrent_calls[name] += 1
            self.values[f"recurrent/{name}/input"].add(x)
            self.values[f"recurrent/{name}/readout"].add(readout)
            if retention is not None:
                self.values[f"recurrent/{name}/retention"].add(retention)
                horizon = -1 / retention.clamp(1e-8, 1 - 1e-7).log()
                self.values[f"recurrent/{name}/efold_updates"].add(horizon)
                self.values[f"recurrent/{name}/near_one"].add((retention > .99).float())
                self.values[f"recurrent/{name}/near_zero"].add((retention < .01).float())
            for key, value in extra.items():
                self.values[f"recurrent/{name}/{key}"].add(value)
            if self.model.config.block_recurrence in ("mlgru", "rg_lru"):
                self.values[f"recurrent/{name}/state"].add(readout)
        return hook

    @torch.no_grad()
    def weight_report(self):
        result = {}
        for name, module in self.model.named_modules():
            if not name.startswith("blocks.") or not isinstance(module, (PredictorLinear, torch.nn.Linear)):
                continue
            w = module.weight.detach().float()
            mode = module.spec.quantization if isinstance(module, PredictorLinear) else "none"
            entry = dict(mode=mode, elements=w.numel(), rms=w.square().mean().sqrt().item())
            if mode in ("ternary_mean", "ternary_median"):
                scale = ternary_scale(w, mode)
                q = ternary_values(w, scale)
                entry.update(scale=scale.item(), negative=(q < 0).float().mean().item(),
                             zero=(q == 0).float().mean().item(), positive=(q > 0).float().mean().item(),
                             relative_mse=((w - q * scale).square().mean() /
                                           w.square().mean().clamp_min(1e-12)).item())
            result[name] = entry
        return result

    def report(self):
        output_error = {
            name: dict(relative_squared_error=numerator / max(denominator, 1e-12),
                       elements=count)
            for name, (numerator, denominator, count) in self.output_error.items()
        }
        fork_summary = None
        if self.model.config.predictive_rule == "global_fork":
            fork_summary = dict(threshold=PREDICTIVE_FORK_THRESHOLD,
                                observed_bytes=self.fork_observed_bytes,
                                triggered_bytes=self.fork_triggered_bytes,
                                trigger_fraction=(self.fork_triggered_bytes / self.fork_observed_bytes
                                                  if self.fork_observed_bytes else 0.0),
                                triggers_at_character_end=self.fork_at_character_end,
                                triggers_inside_character=self.fork_inside_character,
                                added_patch_boundaries=self.fork_added_boundaries,
                                score_histogram={f"{bucket / 10:.1f}-{(bucket + 1) / 10:.1f}":
                                                 self.fork_score_histogram[bucket]
                                                 for bucket in range(10)})
        return dict(config=dict(patching=self.model.config.patching,
                                predictive_rule=self.model.config.predictive_rule,
                                block_quantization=self.model.config.block_quantization,
                                block_activation_bits=self.model.config.block_activation_bits,
                                block_recurrence=self.model.config.block_recurrence,
                                memory=self.model.config.memory,
                                stage_routing=self.model.config.stage_routing,
                                cell_diffusion=self.model.config.cell_diffusion),
                    patches=dict(documents=self.documents, lengths=dict(self.patch_lengths),
                                 completed_bytes=self.patch_bytes, tail_bytes=self.patch_tail_bytes),
                    block_calls=dict(self.block_calls), recurrent_calls=dict(self.recurrent_calls),
                    predictive_fork=fork_summary,
                    surprisal_entropy_ratio=dict(threshold_counts=dict(
                        self.surprisal_entropy_thresholds)),
                    quantized_output_error=output_error,
                    moments={k: v.report() for k, v in self.values.items()},
                    weights=self.weight_report())


@contextmanager
def capture_diagnostics(model):
    """Evaluation-only. Do not use concurrently with training on the same model."""
    observer = Diagnostics(model)
    handles = []
    previous = model.diagnostics
    saved = []
    try:
        model.diagnostics = observer
        for name, block in model.blocks.items():
            handles.append(block.register_forward_hook(observer.block_hook(name)))
        for name, module in model.named_modules():
            if isinstance(module, PredictorLinear) and module.spec.quantization != "none":
                handles.append(module.register_forward_hook(observer.linear_output_hook(name)))
        for name, router in model.routers.items():
            handles.append(router.register_forward_hook(observer.router_hook(name)))
        for name, module in model.named_modules():
            if isinstance(module, BlockMemory):
                saved.append((module, module.diagnostics))
                module.diagnostics = observer.recurrent_hook(name)
        with torch.no_grad():
            yield observer
    finally:
        for handle in handles:
            handle.remove()
        for module, callback in saved:
            module.diagnostics = callback
        model.diagnostics = previous
