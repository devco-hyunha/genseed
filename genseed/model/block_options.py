"""Optional causal memory and precision for the main routed blocks."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..device import safe_sdpa
from ..patching.entropy_predictors import PredictorLinear

QUANTIZATIONS = ("none", "ternary_mean", "ternary_median")
RECURRENCES = ("none", "mlgru", "rg_lru", "gated_delta", "selective_ssm")


def add_block_options(parser):
    parser.add_argument("--kv-heads", type=int, default=None,
                        help="key/value heads for GQA; defaults to half of query heads on new runs")
    parser.add_argument("--layer-loop-start", type=int, default=None)
    parser.add_argument("--layer-loop-layers", type=int, default=None)
    parser.add_argument("--layer-loop-count", type=int, default=None,
                        help="total layer-loop evaluations; 1 disables looping")
    parser.add_argument("--adaptive-loop-target", type=float, default=None,
                        help="target mean loop depth for patch-level adaptive looping (0 disables)")
    parser.add_argument("--block-quantization", choices=QUANTIZATIONS, default=None)
    parser.add_argument("--block-activation-bits", type=int, choices=(0, 4, 8, 16), default=None)
    parser.add_argument("--block-recurrence", choices=RECURRENCES, default=None)
    parser.add_argument("--block-state-size", type=int, default=None,
                        help="state size for selective_ssm")


def block_config_options(args, default_recurrence=None, default_kv_heads=None,
                         default_loop_start=None, default_loop_layers=None, default_loop_count=None):
    options = {name: value for name in ("block_quantization", "block_activation_bits",
                                        "block_recurrence", "block_state_size", "kv_heads",
                                        "layer_loop_start", "layer_loop_layers", "layer_loop_count",
                                        "adaptive_loop_target")
               if (value := getattr(args, name, None)) is not None}
    if default_recurrence is not None:
        options.setdefault("block_recurrence", default_recurrence)
    if default_kv_heads is not None:
        options.setdefault("kv_heads", default_kv_heads)
    for name, value in (("layer_loop_start", default_loop_start),
                        ("layer_loop_layers", default_loop_layers),
                        ("layer_loop_count", default_loop_count)):
        if value is not None:
            options.setdefault(name, value)
    return options


def check_block_options(config, args):
    for name, value in block_config_options(args).items():
        if getattr(config, name) != value:
            raise ValueError(f"{name} differs from checkpoint; use a new model for architecture changes")


@dataclass(frozen=True)
class BlockPrecision:
    quantization: str = "none"
    activation_bits: int = 0
    sparsity: str = "none"

    def __post_init__(self):
        if self.quantization not in QUANTIZATIONS or self.activation_bits not in (0, 4, 8, 16):
            raise ValueError("invalid main block precision")

    def linear(self, input_size, output_size):
        if self.quantization == "none" and not self.activation_bits:
            return nn.Linear(input_size, output_size)
        return PredictorLinear(input_size, output_size, self)


class QuantizedCausalAttention(nn.Module):
    def __init__(self, width, heads, precision):
        super().__init__()
        self.heads = heads
        self.qkv = precision.linear(width, 3 * width)
        self.out = precision.linear(width, width)

    def forward(self, x):
        squeeze = x.ndim == 2
        if squeeze:
            x = x.unsqueeze(0)
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = self.out(y.transpose(1, 2).reshape(b, t, d))
        return out.squeeze(0) if squeeze else out


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Apply SO(2) rotary position embedding along sequence dim 2 of [B, H, T, D]."""
    head_dim = x.size(-1)
    half = head_dim // 2
    if half == 0:
        return x
    seq_len = x.size(2)
    positions = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    inv_freq = 10000.0 ** (-torch.arange(0, half, device=x.device, dtype=torch.float32) / half)
    angles = positions[:, None] * inv_freq[None, :]
    cos = angles.cos().to(x.dtype)[None, None, :, :]
    sin = angles.sin().to(x.dtype)[None, None, :, :]
    x_even = x[..., : 2 * half : 2]
    x_odd = x[..., 1 : 2 * half : 2]
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    rotated = torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)
    if 2 * half < head_dim:
        rotated = torch.cat((rotated, x[..., 2 * half :]), dim=-1)
    return rotated


def _rms_norm_last(x: torch.Tensor) -> torch.Tensor:
    return x / x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()


class GroupedQueryCausalAttention(nn.Module):
    """Causal SDPA with grouped key/value heads, QK-RMSNorm, and SO(2) RoPE."""
    def __init__(self, width, heads, kv_heads, precision):
        super().__init__()
        if width % heads or heads % kv_heads:
            raise ValueError("query heads must divide width and be divisible by kv heads")
        self.heads, self.kv_heads = heads, kv_heads
        self.head_width = width // heads
        self.qkv = precision.linear(width, width + 2 * kv_heads * self.head_width)
        self.out = precision.linear(width, width)

    def forward(self, x):
        squeeze = x.ndim == 2
        if squeeze:
            x = x.unsqueeze(0)
        b, t, width = x.shape
        qkv = self.qkv(x)
        q, k, v = torch.split(qkv, (width, self.kv_heads * self.head_width,
                                   self.kv_heads * self.head_width), dim=-1)
        q = q.reshape(b, t, self.heads, self.head_width).permute(0, 2, 1, 3)
        k = k.reshape(b, t, self.kv_heads, self.head_width).permute(0, 2, 1, 3)
        v = v.reshape(b, t, self.kv_heads, self.head_width).permute(0, 2, 1, 3)
        q = _apply_rope(_rms_norm_last(q))
        k = _apply_rope(_rms_norm_last(k))
        y = safe_sdpa(q, k, v, is_causal=True, enable_gqa=self.kv_heads != self.heads)
        out = self.out(y.transpose(1, 2).reshape(b, t, width))
        return out.squeeze(0) if squeeze else out


def parallel_linear_scan(a: torch.Tensor, b: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """Compute h[t] = a[t] * h[t-1] + b[t] (h[-1] = 0) in O(log T) vectorized steps."""
    length = a.size(dim)
    if length <= 1:
        return b
    if dim != 0:
        a = a.movedim(dim, 0)
        b = b.movedim(dim, 0)
    cur_a, cur_b = a, b
    offset = 1
    while offset < length:
        next_a = torch.cat((cur_a[:offset], cur_a[offset:] * cur_a[:-offset]), dim=0)
        next_b = torch.cat((cur_b[:offset], cur_a[offset:] * cur_b[:-offset] + cur_b[offset:]), dim=0)
        cur_a, cur_b = next_a, next_b
        offset <<= 1
    return cur_b if dim == 0 else cur_b.movedim(0, dim)


class BlockMemory(nn.Module):
    """Causal recurrence over the patches actually routed to this block."""
    def __init__(self, width, kind, state_size, precision):
        super().__init__()
        if kind not in RECURRENCES or kind == "none" or state_size < 1:
            raise ValueError("invalid main block recurrence")
        self.kind = kind
        self.width = width
        self.state_size = state_size
        self.diagnostics = None
        linear = precision.linear
        if kind == "mlgru":
            self.forget = linear(width, width)
            self.candidate = linear(width, width)
            self.gate = linear(width, width)
        elif kind == "rg_lru":
            self.recurrence_gate = linear(width, width)
            self.input_gate = linear(width, width)
            self.base_decay = nn.Parameter(torch.zeros(width))
        elif kind == "gated_delta":
            self.qkv = linear(width, 3 * width)
            self.decay_beta = linear(width, 2)
        else:
            self.delta = linear(width, width)
            self.bc = linear(width, 2 * state_size)
            # Log-uniform multi-scale decay spectrum across state channels (long -> short memory).
            spectrum = torch.linspace(-2.0, 1.5, state_size).unsqueeze(0).expand(width, state_size).clone()
            self.log_a = nn.Parameter(spectrum)
            self.skip = nn.Parameter(torch.ones(width))
        self.out = linear(width, width)

    def forward(self, x, initial_state=None):
        squeeze = x.ndim == 2
        if squeeze:
            if len(x) == 0:
                return x
            x = x.unsqueeze(0)
        elif x.size(1) == 0:
            return x
        if self.kind in ("mlgru", "rg_lru"):
            if self.kind == "mlgru":
                f, c = self.forget(x).sigmoid(), self.candidate(x)
                gain = 1 - f
            else:
                f = self.base_decay.sigmoid().clamp(1e-5, 1 - 1e-5).pow(
                    8 * self.recurrence_gate(x).sigmoid())
                c = self.input_gate(x).sigmoid() * x
                gain = (1 - f.square()).clamp_min(1e-8).sqrt()
            b = gain * c
            if initial_state is not None:
                init = initial_state.unsqueeze(0).unsqueeze(1) if initial_state.ndim == 1 else initial_state.unsqueeze(1)
                b = torch.cat((f[:, :1] * init + b[:, :1], b[:, 1:]), dim=1)
            mixed = parallel_linear_scan(f, b, dim=1)
            if self.diagnostics is not None:
                self.diagnostics(x.detach(), f.detach(), mixed.detach(), {})
            if self.kind == "mlgru":
                mixed = self.gate(x) * mixed.sigmoid()
        elif self.kind == "gated_delta":
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
            decay, beta = self.decay_beta(x).sigmoid().unbind(-1)
            bsz, seq_len, _ = x.shape
            state = (x.new_zeros(bsz, self.width, self.width) if initial_state is None
                     else (initial_state.unsqueeze(0) if initial_state.ndim == 2 else initial_state))
            states = []
            for t in range(seq_len):
                state = decay[:, t, None, None] * state
                pred = torch.bmm(state, k[:, t].unsqueeze(-1)).squeeze(-1)
                error = v[:, t] - pred
                state = state + beta[:, t, None, None] * error.unsqueeze(-1) * k[:, t].unsqueeze(-2)
                states.append(torch.bmm(state, q[:, t].unsqueeze(-1)).squeeze(-1))
            mixed = torch.stack(states, dim=1)
            if self.diagnostics is not None:
                self.diagnostics(x.detach(), decay.detach(), mixed.detach(), {"write_gate": beta.detach()})
        else:
            dt = F.softplus(self.delta(x)).clamp(max=10)
            b_proj, c_proj = self.bc(x).chunk(2, dim=-1)
            a = -self.log_a.exp()
            step = dt.unsqueeze(-1) * a[None, None, :, :]
            decay = step.exp()
            # Singularity-free ZOH discretization: dt * (exp(step) - 1) / step.
            zoh_scale = torch.where(
                step.abs() > 1e-4,
                step.expm1() / step.clamp(max=-1e-4),
                1.0 + 0.5 * step,
            ) * dt.unsqueeze(-1)
            drive = zoh_scale * b_proj.unsqueeze(-2) * x.unsqueeze(-1)
            if initial_state is not None:
                init = initial_state.unsqueeze(0).unsqueeze(1) if initial_state.ndim == 2 else initial_state.unsqueeze(1)
                drive = torch.cat((decay[:, :1] * init + drive[:, :1], drive[:, 1:]), dim=1)
            states = parallel_linear_scan(decay, drive, dim=1)
            mixed = (states * c_proj.unsqueeze(-2)).sum(-1) + self.skip * x
            if self.diagnostics is not None:
                self.diagnostics(x.detach(), decay.detach(), mixed.detach(), {"time_step": dt.detach()})
        out = self.out(mixed)
        return out.squeeze(0) if squeeze else out
