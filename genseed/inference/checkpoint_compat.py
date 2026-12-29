"""Restore optimizer state from supported checkpoint generations."""
from ..train.lr_ranger import ALGORITHM, LEGACY_MIN_LR


def restore_optimizer_state(trainer, snapshot, ranger_state):
    if "optimizer_parameter_names" in snapshot:
        parameters = dict(trainer.model.named_parameters())
        groups = snapshot["optimizer_parameter_names"]
        if len(groups) != len(trainer.optimizer.param_groups):
            raise ValueError("checkpoint requires unsupported optimizer parameter groups")
        for group, names in zip(trainer.optimizer.param_groups, groups):
            group["params"] = [parameters[name] for name in names]
    if ranger_state is None or ranger_state.get("algorithm") == ALGORITHM:
        trainer.optimizer.load_state_dict(snapshot["optimizer"])
    else:
        # Legacy Ranger stored AdamW moments, not RAdam or slow weights.
        trainer.set_current_lr(snapshot["optimizer"]["param_groups"][0]["lr"])


def legacy_ranger_min_lr(ranger_state):
    return ranger_state.get("min_lr", LEGACY_MIN_LR) if ranger_state else None
