"""Byte-level training, independent evaluation and deterministic data order."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import math
import random
from time import perf_counter

import torch

from ..data.corpus_data import Document, check_splits, fingerprint
from ..config_validation import validate_training_options
from ..device import (autocast_context, clip_grad_norm, configure_backend,
                     make_grad_scaler, resolve_amp_dtype)
from .lr_ranger import MIN_LR, Ranger
from .muon import MuonWithAuxAdamW, split_muon_parameters
from .objectives import batch_objective, byte_objective, objective
from ..eval.evaluation import evaluate
from .schedules import WSDSchedule
from ..inference.upgrades import append_parameters, replace_parameters


def training_window(data, limit, epoch, mode):
    if mode == "prefix" or len(data) <= limit + 1:
        return data[:limit + 1]
    end_start = len(data) - limit - 1
    slots = (end_start + limit - 1) // limit + 1
    start = min(epoch % slots * limit, end_start)
    while data[start] & 0xC0 == 0x80:
        start -= 1
    return data[start:start + limit + 1]


class Trainer:
    def __init__(self, model, lr=0.003, seed=7, limit=64, batch_size=1, ranger=False,
                 window_mode="prefix", ranger_min_lr=None,
                 loop_loss_aggregation="arithmetic", optimizer_name=None,
                 wsd_schedule=None, amp="none"):
        validate_training_options(lr, limit, batch_size)
        self.model = model
        self.lr, self.seed, self.limit = lr, seed, limit
        self.batch_size = batch_size
        if loop_loss_aggregation not in {"arithmetic", "geometric"}:
            raise ValueError("loop loss aggregation must be arithmetic or geometric")
        self.loop_loss_aggregation = loop_loss_aggregation
        self.amp_mode = amp
        device = model.embedding.weight.device
        configure_backend(device)
        self.amp_dtype = resolve_amp_dtype(amp, device)
        self.scaler = make_grad_scaler(device, self.amp_dtype)
        self.wsd_schedule = (WSDSchedule.from_dict(wsd_schedule)
                             if isinstance(wsd_schedule, dict) else wsd_schedule)
        self.set_window_mode(window_mode)
        resolved_opt = optimizer_name or ("ranger" if ranger else "adamw")
        if resolved_opt not in {"adamw", "ranger", "muon"}:
            raise ValueError(f"unsupported optimizer: {resolved_opt!r}")
        self.optimizer_name = resolved_opt
        if resolved_opt == "muon":
            if ranger_min_lr is not None:
                raise ValueError("ranger minimum learning rate requires an enabled ranger")
            self.optimizer = MuonWithAuxAdamW(split_muon_parameters(model), lr=lr)
        else:
            self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
            self.configure_learning_rate(ranger=(resolved_opt == "ranger"), ranger_min_lr=ranger_min_lr)
        self.step = 0
        self.documents_seen = 0
        self.history = []

    @property
    def ranger(self):
        return self.optimizer if isinstance(self.optimizer, Ranger) else None

    @property
    def current_lr(self):
        return self.optimizer.param_groups[0]["lr"]

    def set_current_lr(self, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = self.ranger.clamp(lr) if self.ranger is not None else lr

    def set_window_mode(self, mode):
        if mode not in {"prefix", "rotate"}:
            raise ValueError("training window must be prefix or rotate")
        self.window_mode = mode

    def expand_hash_tables(self, buckets):
        replacements = self.model.expand_hash_tables(buckets)
        replace_parameters(self.optimizer, replacements)

    def enable_decoder_window(self, window):
        append_parameters(self.optimizer, self.model.enable_decoder_window(window))

    def expand_blocks(self, count):
        from dataclasses import replace
        from ..model.blt import BLT
        from ..model.sequence import Rule

        source = self.model
        config = source.config
        if config.dna_count != 1 or config.route_groups or config.router_quota:
            raise ValueError("block expansion requires a single DNA without grouped routing or quotas")
        current = sum(map(len, source.layout.stages))
        if count < current:
            raise ValueError("block expansion cannot remove trained blocks")
        if count == current:
            return
        layers = source.sequence.layers
        if layers < 4:
            raise ValueError("block expansion requires at least four layers")
        rules = list(source.sequence.rules)
        growth = list(config.growth_experts)
        sizes = [len(stage) for stage in source.layout.stages]
        existing = {rule.id for rule in rules}
        for _ in range(count - current):
            layer = min(range(2, layers - 1), key=lambda index: sizes[index])
            index = 0
            while f"added_{layer}_{index}" in existing:
                index += 1
            name = f"added_{layer}_{index}"
            existing.add(name)
            rules.append(Rule(name, start=layer, stop=layer + 1, optional=True))
            growth.append(name)
            sizes[layer] += 1
        sequence = replace(source.sequence, rules=tuple(rules), edges=None)
        expanded_config = replace(config, growth_experts=tuple(growth),
                                  max_blocks=max(config.max_blocks, count))
        device = source.embedding.weight.device
        expanded = BLT(sequence, expanded_config).to(device)
        expanded.load_state_dict(source.state_dict(), strict=False)
        old_parameters = dict(source.named_parameters())
        new_parameters = dict(expanded.named_parameters())
        replacements = {}
        for name, parameter in old_parameters.items():
            replacement = new_parameters[name]
            replacement.requires_grad_(parameter.requires_grad)
            replacements[parameter] = replacement
        replace_parameters(self.optimizer, replacements)
        append_parameters(self.optimizer,
                          (parameter for name, parameter in new_parameters.items()
                           if name not in old_parameters))
        self.model = expanded

    def configure_learning_rate(self, lr=None, ranger=None, ranger_min_lr=None):
        enabled = self.ranger is not None if ranger is None else ranger
        if ranger_min_lr is not None and not enabled:
            raise ValueError("ranger minimum learning rate requires an enabled ranger")
        if lr is not None and (not math.isfinite(lr) or lr <= 0):
            raise ValueError("learning rate must be positive and finite")
        if enabled != (self.ranger is not None):
            if enabled:
                minimum = MIN_LR if ranger_min_lr is None else ranger_min_lr
                self.optimizer = Ranger(self.model.parameters(), self.current_lr, min_lr=minimum)
                self.optimizer_name = "ranger"
            else:
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.current_lr)
                self.optimizer_name = "adamw"
        elif ranger_min_lr is not None:
            self.ranger.set_min_lr(ranger_min_lr)
        if lr is not None:
            self.lr = lr
            self.set_current_lr(lr)

    def train(self, documents, steps, lr_trace=None, *, should_stop=None, batch_workers=1,
              stop_at_documents=None, step_callback=None):
        if batch_workers < 1:
            raise ValueError("batch_workers must be positive")
        workers = min(batch_workers, self.batch_size)
        if workers > 1 and self.model.embedding.weight.device.type != "cpu":
            raise ValueError("batch workers require a CPU model")
        with ThreadPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
            return self._train(documents, steps, lr_trace, should_stop, pool, stop_at_documents,
                               step_callback)

    def _train(self, documents, steps, lr_trace, should_stop, pool, stop_at_documents=None,
               step_callback=None):
        if steps < 0 or not documents:
            raise ValueError("invalid training schedule")
        losses = []
        self.model.train()
        order_epoch = None
        for _ in range(steps):
            step_started = perf_counter()
            if stop_at_documents is not None and self.documents_seen >= stop_at_documents:
                break
            if should_stop is not None and should_stop():
                break
            batch = []
            source_bytes = Counter()
            batch_sources = []
            end = self.documents_seen + self.batch_size
            if stop_at_documents is not None:
                end = min(end, stop_at_documents)
            for cursor in range(self.documents_seen, end):
                epoch, index = divmod(cursor, len(documents))
                if epoch != order_epoch:
                    order = list(range(len(documents)))
                    random.Random(self.seed + epoch).shuffle(order)
                    order_epoch = epoch
                document = documents[order[index]]
                if document.completion_start is None:
                    data = training_window(document.data, self.limit, epoch, self.window_mode)
                else:
                    data = document.data[:self.limit + 1]
                batch.append((data, document.completion_start or 1))
                batch_sources.append(document.source)
                source_bytes[document.source] += len(data) - (document.completion_start or 1)
            if any(not 0 < first_target < len(data) for data, first_target in batch):
                raise ValueError("byte budget must include at least one target byte past the prompt")
            target_bytes = sum(len(data) - first_target for data, first_target in batch)
            device = self.model.embedding.weight.device
            if self.wsd_schedule is not None:
                self.set_current_lr(self.wsd_schedule.lr_at(self.step))
            self.optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            source_losses = Counter()
            step_depths = []
            step_aux = []
            if pool is None and device.type != "cpu" and len(batch) > 1:
                with autocast_context(device, self.amp_dtype):
                    raw_loss, _, output, per_row = batch_objective(
                        self.model, batch, self.loop_loss_aggregation
                    )
                    scaled_loss = raw_loss / target_bytes
                if not torch.isfinite(scaled_loss):
                    raise FloatingPointError("nonfinite training loss")
                if self.scaler is not None:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                batch_loss = float(scaled_loss.item())
                step_depths.append(output.mean_loop_depth)
                if output.aux_loss is not None:
                    step_aux.append(float(output.aux_loss.detach().item()))
                if step_callback is not None:
                    for source, row_loss in zip(batch_sources, per_row):
                        source_losses[source] += row_loss
            else:
                def document_loss(example):
                    data, first_target = example
                    with autocast_context(device, self.amp_dtype):
                        return byte_objective(self.model, data, first_target,
                                              self.loop_loss_aggregation)

                losses_for_batch = (pool.map(document_loss, batch) if pool else
                                    map(document_loss, batch))
                for source, (loss, _count, output) in zip(batch_sources, losses_for_batch):
                    loss = loss / target_bytes
                    if not torch.isfinite(loss):
                        raise FloatingPointError("nonfinite training loss")
                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    value = loss.item()
                    batch_loss += value
                    step_depths.append(output.mean_loop_depth)
                    if output.aux_loss is not None:
                        step_aux.append(float(output.aux_loss.detach().item()))
                    if step_callback is not None:
                        source_losses[source] += value * target_bytes
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                grad_norm = clip_grad_norm(self.model.parameters(), 1.0, device=device, error_if_nonfinite=False)
                lr_used = self.current_lr
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                grad_norm = clip_grad_norm(self.model.parameters(), 1.0, device=device, error_if_nonfinite=True)
                lr_used = self.current_lr
                self.optimizer.step()
            if hasattr(self.model, "update_routing_biases"):
                self.model.update_routing_biases()
            self.step += 1
            self.documents_seen = end
            if self.wsd_schedule is not None:
                self.set_current_lr(self.wsd_schedule.lr_at(self.step))
            if lr_trace is not None:
                lr_trace.append(dict(step=self.step, used=lr_used, next=self.current_lr))
            losses.append(batch_loss)
            if step_callback is not None:
                step_callback(dict(step=self.step, documents_seen=self.documents_seen,
                                   loss_nats=batch_loss, bpb=batch_loss / math.log(2),
                                   target_bytes=target_bytes, source_bytes=dict(source_bytes),
                                   source_bpb={key: value / source_bytes[key] / math.log(2)
                                               for key, value in source_losses.items()},
                                   lr_used=lr_used, lr_next=self.current_lr,
                                   lr_alignment=self.optimizer.param_groups[0].get("lr_alignment"),
                                   grad_norm_before_clip=float(grad_norm),
                                   mean_loop_depth=(sum(step_depths) / len(step_depths)
                                                    if step_depths else 1.0),
                                   aux_loss=(sum(step_aux) / len(step_aux) if step_aux else None),
                                   seconds=perf_counter() - step_started))
        return losses

