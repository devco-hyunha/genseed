"""Causal, trainable next-byte predictors for experimental patch boundaries.

These are PyTorch reference implementations. Quantization is fake quantization;
it does not provide integer kernels or neuromorphic hardware execution.
"""
from dataclasses import asdict, dataclass
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

from ..model.quantization import ternary_scale, ternary_values


@dataclass(frozen=True)
class PredictorSpec:
    kind: str = "transformer"
    width: int = 64
    heads: int = 4
    context: int = 64
    state_size: int = 4
    quantization: str = "none"
    activation_bits: int = 0
    sparsity: str = "none"

    def __post_init__(self):
        if self.kind not in {"transformer", "mlgru", "rg_lru", "gated_delta", "selective_ssm"}:
            raise ValueError("unknown neural entropy predictor")
        if self.width < 4 or self.heads < 1 or self.width % self.heads or self.context < 2 or self.state_size < 1:
            raise ValueError("invalid predictor dimensions")
        if self.quantization not in {"none", "ternary_mean", "ternary_median", "int8"}:
            raise ValueError("unknown predictor quantization")
        if self.activation_bits not in {0, 4, 8, 16} or self.sparsity not in {"none", "2:4"}:
            raise ValueError("invalid predictor precision or sparsity")
        if self.sparsity == "2:4" and self.width % 4:
            raise ValueError("2:4 sparsity requires width divisible by four")


def fake_activation(x, bits):
    if not bits:
        return x
    limit = 2 ** (bits - 1) - 1
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / limit
    quantized = (x / scale).round().clamp(-limit - 1, limit) * scale
    return x + (quantized - x).detach()


class PredictorLinear(nn.Linear):
    def __init__(self, input_size, output_size, spec):
        super().__init__(input_size, output_size)
        self.spec = spec
        if spec.sparsity == "2:4" and input_size % 4:
            raise ValueError("2:4 linear input size must be divisible by four")

    def forward(self, x):
        weight = self.weight
        if self.spec.sparsity == "2:4":
            groups = weight.reshape(weight.size(0), -1, 4)
            indices = groups.detach().abs().topk(2, dim=-1).indices
            mask = torch.zeros_like(groups).scatter_(-1, indices, 1)
            weight = (groups * mask).reshape_as(weight)
        mode = self.spec.quantization
        if mode != "none":
            if mode == "int8":
                magnitude = weight.detach().abs()
                scale = magnitude.amax().clamp_min(1e-8) / 127
                quantized = (weight / scale).round().clamp(-128, 127) * scale
            else:
                scale = ternary_scale(weight, mode)
                quantized = ternary_values(weight, scale) * scale
            weight = weight + (quantized - weight).detach()
        return F.linear(fake_activation(x, self.spec.activation_bits), weight, self.bias)


class NeuralEntropyPredictor(nn.Module):
    """One causal mixing layer. Outputs logits for the byte after each input byte."""

    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        d = spec.width
        linear = lambda a, b: PredictorLinear(a, b, spec)
        self.embedding = nn.Embedding(256, d)
        self.norm = nn.LayerNorm(d)
        self.out_norm = nn.LayerNorm(d)
        self.output = linear(d, 256)
        if spec.kind == "transformer":
            self.position = nn.Embedding(spec.context, d)
            self.qkv = linear(d, 3 * d)
            self.mix_out = linear(d, d)
            self.ff = nn.Sequential(nn.LayerNorm(d), linear(d, 2 * d), nn.GELU(), linear(2 * d, d))
        elif spec.kind == "mlgru":
            self.forget = linear(d, d)
            self.candidate = linear(d, d)
            self.gate = linear(d, d)
            self.mix_out = linear(d, d)
        elif spec.kind == "rg_lru":
            self.recurrence_gate = linear(d, d)
            self.input_gate = linear(d, d)
            self.base_decay = nn.Parameter(torch.zeros(d))
            self.mix_out = linear(d, d)
        elif spec.kind == "gated_delta":
            self.qkv = linear(d, 3 * d)
            self.decay_beta = linear(d, 2)
            self.mix_out = linear(d, d)
        else:
            n = spec.state_size
            self.delta = linear(d, d)
            self.bc = linear(d, 2 * n)
            self.log_a = nn.Parameter(torch.zeros(d, n))
            self.skip = nn.Parameter(torch.ones(d))
            self.mix_out = linear(d, d)

    def forward(self, tokens):
        if tokens.ndim != 2 or not 0 < tokens.size(1) <= self.spec.context:
            raise ValueError("predictor expects [batch, length] within its context")
        x = self.norm(self.embedding(tokens))
        kind = self.spec.kind
        if kind == "transformer":
            positions = torch.arange(x.size(1), device=x.device)
            x = x + self.position(positions)
            b, t, d = x.shape
            h = self.spec.heads
            q, k, v = self.qkv(x).reshape(b, t, 3, h, d // h).permute(2, 0, 3, 1, 4)
            mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            mixed = self.mix_out(mixed.transpose(1, 2).reshape(b, t, d))
            mixed = mixed + self.ff(x + mixed)
        elif kind in {"mlgru", "rg_lru"}:
            if kind == "mlgru":
                f = self.forget(x).sigmoid()
                c = self.candidate(x)
            else:
                f = self.base_decay.sigmoid().clamp(1e-5, 1 - 1e-5).pow(8 * self.recurrence_gate(x).sigmoid())
                c = self.input_gate(x).sigmoid() * x
            state = torch.zeros_like(x[:, 0])
            states = []
            for t in range(x.size(1)):
                a = f[:, t]
                gain = (1 - a) if kind == "mlgru" else (1 - a.square()).clamp_min(1e-8).sqrt()
                state = a * state + gain * c[:, t]
                states.append(state)
            mixed = torch.stack(states, dim=1)
            if kind == "mlgru":
                mixed = self.gate(x) * mixed.sigmoid()
            mixed = self.mix_out(mixed)
        elif kind == "gated_delta":
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
            decay, beta = self.decay_beta(x).sigmoid().unbind(-1)
            state = x.new_zeros(x.size(0), x.size(-1), x.size(-1))
            states = []
            for t in range(x.size(1)):
                state = decay[:, t, None, None] * state
                key = k[:, t]
                error = v[:, t] - torch.bmm(state, key.unsqueeze(-1)).squeeze(-1)
                state = state + beta[:, t, None, None] * error.unsqueeze(-1) * key.unsqueeze(-2)
                states.append(torch.bmm(state, q[:, t].unsqueeze(-1)).squeeze(-1))
            mixed = self.mix_out(torch.stack(states, dim=1))
        else:
            dt = F.softplus(self.delta(x)).clamp(max=10)
            b, c = self.bc(x).chunk(2, dim=-1)
            a = -self.log_a.exp()
            state = x.new_zeros(x.size(0), self.spec.width, self.spec.state_size)
            states = []
            for t in range(x.size(1)):
                step = dt[:, t, :, None] * a
                abar = step.exp()
                bbar = step.expm1() / a * b[:, t, None, :]
                state = abar * state + bbar * x[:, t, :, None]
                states.append((state * c[:, t, None, :]).sum(-1) + self.skip * x[:, t])
            mixed = self.mix_out(torch.stack(states, dim=1))
        return self.output(self.out_norm(x + mixed))

    @torch.no_grad()
    def next_entropies(self, tokens):
        """Exact rolling-window entropy, using only the prefix at each position."""
        if tokens.ndim != 1 or not len(tokens):
            raise ValueError("expected a nonempty byte vector")
        context = self.spec.context
        pieces = []

        def entropy(logits):
            p = logits.float().softmax(-1)
            return torch.special.entr(p).sum(-1) / math.log(2)

        first = min(len(tokens), context - 1)
        if first:
            pieces.append(entropy(self(tokens[:first][None])[0]))
        if len(tokens) >= context:
            windows = tokens.unfold(0, context, 1)
            for start in range(0, len(windows), 128):
                pieces.append(entropy(self(windows[start:start + 128])[:, -1]))
        return torch.cat(pieces)


def save_predictor(path, predictor, dataset, steps):
    torch.save(dict(spec=asdict(predictor.spec), weights=predictor.state_dict(),
                    dataset=dataset, steps=steps), path)


def load_predictor(path, dataset=None):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if dataset is not None and data["dataset"] != dataset:
        raise ValueError("entropy predictor training dataset mismatch")
    predictor = NeuralEntropyPredictor(PredictorSpec(**data["spec"]))
    predictor.load_state_dict(data["weights"])
    return predictor.eval(), data


def train_predictor(documents, spec, *, steps=1000, batch_size=16, seed=7, lr=0.001):
    """Explicit offline training on training documents only, with no cross-document windows."""
    if steps < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("invalid predictor training settings")
    eligible = [doc for doc in documents if len(doc.data) >= spec.context + 1]
    if not eligible:
        raise ValueError("no training document is long enough for the predictor context")
    rng = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = NeuralEntropyPredictor(spec)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        model.train()
        for step in range(steps):
            windows = []
            for _ in range(batch_size):
                data = rng.choice(eligible).data
                start = rng.randrange(len(data) - spec.context)
                windows.append(list(data[start:start + spec.context + 1]))
            tokens = torch.tensor(windows, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            logits = model(tokens[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, 256), tokens[:, 1:].reshape(-1))
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite predictor loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if (step + 1) % 100 == 0 or step + 1 == steps:
                print(f"predictor step={step + 1} loss_nats={loss.item():.6f}", flush=True)
    return model.eval()
