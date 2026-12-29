"""Shared fake-quantization calculations for model weights."""
import torch


def ternary_scale(weight, mode):
    magnitude = weight.detach().abs()
    if mode == "ternary_median":
        return magnitude.median().clamp_min(1e-8)
    if mode == "ternary_mean":
        return magnitude.mean().clamp_min(1e-8)
    raise ValueError("ternary scale requires mean or median mode")


def ternary_values(weight, scale):
    return (weight / scale).round().clamp(-1, 1)
