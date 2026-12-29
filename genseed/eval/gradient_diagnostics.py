"""Parameter-gradient summaries for block-level diagnostics."""
import torch


@torch.no_grad()
def gradient_report(model):
    """Norms of gradients left after the optimizer's global clipping."""
    groups = {}
    for name, parameter in model.named_parameters():
        parts = name.split(".")
        key = ".".join(parts[:2]) if parts[0] in ("blocks", "routers", "advice") else parts[0]
        groups.setdefault(key, []).append(parameter)
    result = {}
    for name, params in groups.items():
        grads = [parameter.grad.detach() for parameter in params if parameter.grad is not None]
        norm = torch.stack([gradient.norm() for gradient in grads]).norm().item() if grads else 0.0
        result[name] = dict(norm_after_clip=norm, tensors_with_grad=len(grads), tensors=len(params))
    return result
