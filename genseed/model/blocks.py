"""Causal global and local attention blocks used by BLT."""
import torch
from torch import nn
from torch.nn import functional as F

from .block_options import (BlockMemory, BlockPrecision, GroupedQueryCausalAttention,
                            QuantizedCausalAttention)


class SwiGLUFFN(nn.Module):
    """Parameter-matched SwiGLU feed-forward network: down(silu(gate(x)) * up(x))."""

    def __init__(self, in_dim: int, out_dim: int, precision: BlockPrecision):
        super().__init__()
        hidden = max(4, ((4 * in_dim // 3) + 3) // 4 * 4) if in_dim >= 4 else max(2, 2 * in_dim)
        self.gate_up = precision.linear(in_dim, 2 * hidden)
        self.down = precision.linear(hidden, out_dim)

    def __getitem__(self, index):
        return (self.gate_up, self.down)[index]

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class GlobalBlock(nn.Module):
    def __init__(self, width, heads, kind, quantization="none", activation_bits=0,
                 recurrence="none", state_size=4, kv_heads=None, shared_basis_rank=0,
                 use_swiglu=False, layer_scale_init=0.0):
        super().__init__()
        precision = BlockPrecision(quantization, activation_bits)
        if kind == "context" and kv_heads is not None:
            self.attention = GroupedQueryCausalAttention(width, heads, kv_heads, precision)
        elif kind == "context" and (quantization != "none" or activation_bits):
            self.attention = QuantizedCausalAttention(width, heads, precision)
        else:
            self.attention = (nn.MultiheadAttention(width, heads, batch_first=True)
                              if kind == "context" else None)
        self.norm = nn.LayerNorm(width)
        self.shared_basis_rank = shared_basis_rank
        if shared_basis_rank > 0:
            self.ff_norm = nn.LayerNorm(width)
            self.ff = (SwiGLUFFN(shared_basis_rank, width, precision)
                       if use_swiglu else nn.Sequential(
                           precision.linear(shared_basis_rank, 2 * shared_basis_rank),
                           nn.GELU(), precision.linear(2 * shared_basis_rank, width)))
        else:
            self.ff_norm = nn.LayerNorm(width) if use_swiglu else None
            self.ff = (SwiGLUFFN(width, width, precision)
                       if use_swiglu else nn.Sequential(
                           nn.LayerNorm(width), precision.linear(width, 2 * width),
                           nn.GELU(), precision.linear(2 * width, width)))
        self.memory_norm = nn.LayerNorm(width) if recurrence != "none" else None
        self.recurrent = (BlockMemory(width, recurrence, state_size, precision)
                          if recurrence != "none" else None)
        self.attn_scale = (nn.Parameter(torch.full((width,), float(layer_scale_init)))
                           if layer_scale_init > 0 and self.attention is not None else None)
        self.rec_scale = (nn.Parameter(torch.full((width,), float(layer_scale_init)))
                          if layer_scale_init > 0 and self.recurrent is not None else None)
        self.ff_scale = (nn.Parameter(torch.full((width,), float(layer_scale_init)))
                         if layer_scale_init > 0 else None)

    def forward(self, states, shared_basis=None):
        if isinstance(self.attention, (QuantizedCausalAttention, GroupedQueryCausalAttention)):
            attn_out = self.attention(self.norm(states))
            states = states + (self.attn_scale * attn_out if self.attn_scale is not None else attn_out)
        elif self.attention is not None:
            squeeze = states.ndim == 2
            normalized = self.norm(states)
            if squeeze:
                normalized = normalized.unsqueeze(0)
            seq_len = normalized.size(1)
            mask = torch.ones(seq_len, seq_len, device=states.device, dtype=torch.bool).triu(1)
            attended, _ = self.attention(normalized, normalized, normalized,
                                         attn_mask=mask, need_weights=False)
            attn_out = attended.squeeze(0) if squeeze else attended
            states = states + (self.attn_scale * attn_out if self.attn_scale is not None else attn_out)
        if self.recurrent is not None:
            rec_out = self.recurrent(self.memory_norm(states))
            states = states + (self.rec_scale * rec_out if self.rec_scale is not None else rec_out)
        if self.shared_basis_rank > 0:
            if shared_basis is None:
                raise ValueError("shared_basis module is required when shared_basis_rank > 0")
            ff_out = self.ff(shared_basis(self.ff_norm(states)))
        elif self.ff_norm is not None:
            ff_out = self.ff(self.ff_norm(states))
        else:
            ff_out = self.ff(states)
        return states + (self.ff_scale * ff_out if self.ff_scale is not None else ff_out)


class LocalDecoderAttention(nn.Module):
    def __init__(self, width, heads, window):
        super().__init__()
        self.window = window
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        nn.init.zeros_(self.attention.out_proj.weight)
        nn.init.zeros_(self.attention.out_proj.bias)

    def forward(self, states):
        normalized = self.norm(states).unsqueeze(0)
        chunks = []
        for start in range(0, len(states), self.window):
            end = min(start + self.window, len(states))
            left = max(0, start - self.window + 1)
            positions = torch.arange(left, end, device=states.device)
            distance = positions[start - left:, None] - positions[None, :]
            mask = (distance < 0) | (distance >= self.window)
            context = normalized[:, left:end]
            attended, _ = self.attention(normalized[:, start:end], context, context,
                                         attn_mask=mask, need_weights=False)
            chunks.append(attended[0])
        return states + torch.cat(chunks)
