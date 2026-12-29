"""Deterministic selection helpers for routed blocks."""
import torch


def quota_routes(scores, quota):
    """Select one eligible block per patch with causal, per-row capacity."""
    preferences = scores.detach().argsort(dim=1, descending=True, stable=True).tolist()
    count = scores.shape[1]
    block = quota * count
    choices = []
    for position, order in enumerate(preferences):
        if position % block == 0:
            capacity = [quota] * count
        selected = next(index for index in order if capacity[index])
        capacity[selected] -= 1
        choices.append(selected)
    indices = torch.tensor(choices, device=scores.device, dtype=torch.long)
    return indices[:, None] == torch.arange(count, device=scores.device)[None, :]
