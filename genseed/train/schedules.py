"""Learning-rate schedules for multi-stage curriculum and single-run training."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class WSDSchedule:
    """Warmup -> Stable -> Cosine-Decay schedule compatible with multi-stage resume."""
    total_steps: int
    peak_lr: float
    min_lr: float = 1e-4
    warmup_steps: int = 0
    decay_steps: int = 0

    def __post_init__(self):
        if self.total_steps < 1:
            raise ValueError("total_steps must be positive")
        if not math.isfinite(self.peak_lr) or self.peak_lr <= 0:
            raise ValueError("peak_lr must be positive and finite")
        if not math.isfinite(self.min_lr) or self.min_lr < 0 or self.min_lr > self.peak_lr:
            raise ValueError("min_lr must be in [0, peak_lr]")
        if self.warmup_steps < 0 or self.decay_steps < 0:
            raise ValueError("warmup_steps and decay_steps must be nonnegative")
        if self.warmup_steps + self.decay_steps > self.total_steps:
            raise ValueError("warmup_steps + decay_steps cannot exceed total_steps")

    def lr_at(self, step: int) -> float:
        if step < 0:
            step = 0
        if self.warmup_steps > 0 and step < self.warmup_steps:
            fraction = (step + 1) / self.warmup_steps
            return self.min_lr + (self.peak_lr - self.min_lr) * fraction
        decay_start = self.total_steps - self.decay_steps
        if self.decay_steps > 0 and step >= decay_start:
            if self.decay_steps == 1:
                return self.min_lr
            progress = min(1.0, (step - decay_start) / (self.decay_steps - 1))
            return self.min_lr + (self.peak_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress)) / 2.0
        return self.peak_lr

    def to_dict(self) -> dict:
        return {"kind": "wsd", **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict | None):
        if not data:
            return None
        if data.get("kind") != "wsd":
            raise ValueError(f"unsupported schedule kind: {data.get('kind')!r}")
        fields = {key: data[key] for key in ("total_steps", "peak_lr", "min_lr", "warmup_steps", "decay_steps")}
        return cls(**fields)
