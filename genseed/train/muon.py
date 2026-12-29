"""Hybrid Muon (2D matrix orthogonalization) + AdamW (1D/embedding) optimizer.

Based on "Muon is Scalable for LLM Training" (Liu et al., arXiv:2502.16982):
2D hidden weight matrices are updated via Newton-Schulz orthogonalized momentum
with Moonlight RMS scaling (0.2 * sqrt(max(m, n))), while embeddings, output
heads, routers, biases, and normalization parameters use decoupled AdamW.
"""
import math

import torch

from ..device import cuda_has_native_bf16

EXCLUDED_MUON_PREFIXES = ("embedding", "hash_tables", "output", "routers", "advice", "group_router")


def zeropower_via_newtonschulz5(gradient: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the nearest orthogonal matrix via 5-step Newton-Schulz iteration."""
    if gradient.ndim != 2:
        raise ValueError("Newton-Schulz orthogonalization requires a 2D tensor")
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if cuda_has_native_bf16(gradient.device) else torch.float32
    x = gradient.to(work_dtype)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.T
    return x.to(gradient.dtype)


def is_muon_parameter(name: str, parameter: torch.Tensor) -> bool:
    if parameter.ndim != 2 or min(parameter.shape) < 2:
        return False
    return not any(name == prefix or name.startswith(prefix + ".") for prefix in EXCLUDED_MUON_PREFIXES)


def split_muon_parameters(model):
    muon_params, adam_params = [], []
    for name, parameter in model.named_parameters():
        if is_muon_parameter(name, parameter):
            muon_params.append(parameter)
        else:
            adam_params.append(parameter)
    groups = []
    if muon_params:
        groups.append({"params": muon_params, "use_muon": True})
    if adam_params:
        groups.append({"params": adam_params, "use_muon": False})
    return groups


class MuonWithAuxAdamW(torch.optim.Optimizer):
    """Apply Muon to 2D hidden matrices and decoupled AdamW to remaining parameters."""

    def __init__(self, param_groups, lr=0.003, momentum=0.95, nesterov=True, ns_steps=5,
                 betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        betas=betas, eps=eps, weight_decay=weight_decay, use_muon=False)
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            if group.get("use_muon", False):
                momentum = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]
                for parameter in group["params"]:
                    if parameter.grad is None:
                        continue
                    grad = parameter.grad
                    state = self.state[parameter]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.zeros_like(grad)
                        state["momentum_buffer"] = buf
                    buf.mul_(momentum).add_(grad)
                    update_in = grad.add(buf, alpha=momentum) if nesterov else buf
                    orthogonal = zeropower_via_newtonschulz5(update_in, steps=ns_steps)
                    # Moonlight RMS scaling aligns Muon step norm with AdamW's lr scale.
                    scale = 0.2 * math.sqrt(max(parameter.size(0), parameter.size(1)))
                    if weight_decay:
                        parameter.mul_(1.0 - lr * weight_decay)
                    parameter.add_(orthogonal, alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for parameter in group["params"]:
                    if parameter.grad is None:
                        continue
                    grad = parameter.grad
                    state = self.state[parameter]
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(parameter)
                        state["exp_avg_sq"] = torch.zeros_like(parameter)
                    state["step"] += 1
                    step = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    bias_c1 = 1.0 - beta1 ** step
                    bias_c2 = 1.0 - beta2 ** step
                    step_size = lr / bias_c1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_c2)).add_(eps)
                    if weight_decay and parameter.ndim >= 2:
                        parameter.mul_(1.0 - lr * weight_decay)
                    parameter.addcdiv_(exp_avg, denom, value=-step_size)
        return loss
