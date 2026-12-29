"""Atomic checkpoint generations at document boundaries."""
from dataclasses import asdict
import os
from pathlib import Path
import random
import tempfile

import torch

from ..model.blt import BLT, Config
from .checkpoint_compat import legacy_ranger_min_lr, restore_optimizer_state
from ..device import is_cuda, resolve_device
from ..train.lr_ranger import ALGORITHM
from ..model.sequence import Sequence
from ..train.training import Trainer


def snapshot(trainer, dataset):
    names = {parameter: name for name, parameter in trainer.model.named_parameters()}
    return dict(version=1, dataset=dataset, sequence=trainer.model.sequence.to_dict(),
                config=asdict(trainer.model.config), model=trainer.model.state_dict(),
                optimizer=trainer.optimizer.state_dict(), lr=trainer.lr, seed=trainer.seed,
                optimizer_parameter_names=[[names[parameter] for parameter in group["params"]]
                                           for group in trainer.optimizer.param_groups],
                limit=trainer.limit, step=trainer.step, history=trainer.history,
                batch_size=trainer.batch_size, documents_seen=trainer.documents_seen,
                window_mode=trainer.window_mode,
                loop_loss_aggregation=trainer.loop_loss_aggregation,
                optimizer_name=trainer.optimizer_name,
                wsd_schedule=trainer.wsd_schedule.to_dict() if trainer.wsd_schedule is not None else None,
                ranger=dict(algorithm=ALGORITHM, min_lr=trainer.ranger.min_lr) if trainer.ranger is not None else None,
                torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                cuda_rng=torch.cuda.get_rng_state_all() if trainer.model.embedding.weight.is_cuda else [])


def save(path, trainer, dataset, previous=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(dict(active=snapshot(trainer, dataset), previous=previous), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_state(path, rollback=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    value = state["previous" if rollback else "active"]
    if value is None or value["version"] != 1:
        raise ValueError("checkpoint version or previous generation does not match")
    return value, state["previous"]


def restore_model(value, device="cpu"):
    target = resolve_device(device)
    model = BLT(Sequence.from_dict(value["sequence"]), Config(**value["config"])).to(target)
    model.load_state_dict(value["model"])
    return model


def load_for_generation(path, device="cpu"):
    value, _ = read_state(path, rollback=False)
    target = resolve_device(device)
    devices = [target] if is_cuda(target) else []
    with torch.random.fork_rng(devices=devices):
        model = restore_model(value, target)
    return model.eval()


def load(path, dataset, device="cpu", rollback=False, amp="none"):
    value, previous = read_state(path, rollback)
    if value["dataset"] != dataset:
        raise ValueError("checkpoint dataset does not match")
    target = resolve_device(device)
    model = restore_model(value, target)
    ranger_state = value.get("ranger")
    optimizer_name = value.get("optimizer_name") or ("ranger" if ranger_state is not None else "adamw")
    trainer = Trainer(model, value["lr"], value["seed"], value["limit"],
                      batch_size=value.get("batch_size", 1),
                      window_mode=value.get("window_mode", "prefix"),
                      ranger=optimizer_name == "ranger",
                      ranger_min_lr=legacy_ranger_min_lr(ranger_state) if optimizer_name == "ranger" else None,
                      loop_loss_aggregation=value.get("loop_loss_aggregation", "arithmetic"),
                      optimizer_name=optimizer_name,
                      wsd_schedule=value.get("wsd_schedule"),
                      amp=amp)
    restore_optimizer_state(trainer, value, ranger_state if optimizer_name == "ranger" else None)
    trainer.step, trainer.history = value["step"], value["history"]
    trainer.documents_seen = value.get("documents_seen", trainer.step)
    torch.set_rng_state(value["torch_rng"])
    random.setstate(value["python_rng"])
    if is_cuda(target) and value["cuda_rng"]:
        torch.cuda.set_rng_state_all(value["cuda_rng"])
    return trainer, None if rollback else previous


_read_state = read_state
_restore_model = restore_model
