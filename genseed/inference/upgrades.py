"""Optimizer parameter and state transfer for model structure upgrades."""
import torch


def replace_parameters(optimizer, replacements):
    for group in optimizer.param_groups:
        group["params"] = [replacements.get(parameter, parameter) for parameter in group["params"]]
    for before, after in replacements.items():
        state = optimizer.state.pop(before, None)
        if state:
            if before.ndim and after.ndim and before.shape != after.shape:
                repeats = after.shape[0] // before.shape[0]
                state = {
                    key: value.repeat(repeats, 1)
                    if isinstance(value, torch.Tensor) and value.shape == before.shape else value
                    for key, value in state.items()
                }
            optimizer.state[after] = state


def append_parameters(optimizer, parameters, group_index=0):
    optimizer.param_groups[group_index]["params"].extend(parameters)
