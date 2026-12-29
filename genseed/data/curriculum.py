"""Declarative curriculum manifest and deterministic source-weighted sampling."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random


@dataclass(frozen=True)
class CurriculumStage:
    name: str
    source_weights: dict[str, float]
    target_steps: int | None = None
    max_regression_bpb: float | None = None

    def __post_init__(self):
        if not self.name:
            raise ValueError("curriculum stage name must be nonempty")
        if not self.source_weights or any(weight < 0 for weight in self.source_weights.values()):
            raise ValueError("source_weights must be nonempty with nonnegative weights")
        if sum(self.source_weights.values()) <= 0:
            raise ValueError("source_weights must have a positive sum")
        if self.target_steps is not None and self.target_steps < 1:
            raise ValueError("target_steps must be positive")


@dataclass(frozen=True)
class CurriculumManifest:
    version: int
    stages: tuple[CurriculumStage, ...]

    def stage(self, name: str) -> CurriculumStage:
        for item in self.stages:
            if item.name == name:
                return item
        available = ", ".join(item.name for item in self.stages)
        raise KeyError(f"unknown curriculum stage {name!r}; available: {available}")

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "stages": [
                {
                    "name": s.name,
                    "source_weights": dict(s.source_weights),
                    "target_steps": s.target_steps,
                    "max_regression_bpb": s.max_regression_bpb,
                }
                for s in self.stages
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CurriculumManifest":
        version = int(data.get("version", 1))
        if version != 1:
            raise ValueError(f"unsupported curriculum manifest version: {version}")
        stages = tuple(
            CurriculumStage(
                name=entry["name"],
                source_weights={str(k): float(v) for k, v in entry["source_weights"].items()},
                target_steps=entry.get("target_steps"),
                max_regression_bpb=entry.get("max_regression_bpb"),
            )
            for entry in data["stages"]
        )
        if not stages:
            raise ValueError("curriculum manifest must define at least one stage")
        return cls(version=version, stages=stages)


def load_curriculum(path: Path | str) -> CurriculumManifest:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return CurriculumManifest.from_dict(raw)


def apply_curriculum_stage(documents, stage: CurriculumStage, total_chunks: int | None = None,
                           seed: int = 7):
    """Build a deterministic document schedule matching stage.source_weights.

    Sources missing from `documents` are skipped and remaining weights are
    renormalized. If a source has fewer unique chunks than its quota, it wraps
    around deterministically with a per-cycle shuffle.
    """
    by_source = defaultdict(list)
    for doc in documents:
        by_source[doc.source].append(doc)

    active_weights = {
        src: w for src, w in stage.source_weights.items()
        if w > 0 and by_source.get(src)
    }
    if not active_weights:
        raise ValueError(f"no documents match curriculum stage {stage.name!r}")

    total_weight = sum(active_weights.values())
    norm_weights = {src: w / total_weight for src, w in active_weights.items()}
    count = len(documents) if total_chunks is None else int(total_chunks)
    if count < 1:
        raise ValueError("total_chunks must be positive")

    # Deterministic per-source iterators with cycle reshuffling.
    rng = random.Random(seed)
    pools = {}
    cursors = {}
    cycles = {}
    for src in sorted(norm_weights):
        items = list(by_source[src])
        random.Random(seed + hash(src) % 100003).shuffle(items)
        pools[src] = items
        cursors[src] = 0
        cycles[src] = 0

    emitted = Counter()
    selected = []
    sources = sorted(norm_weights)
    for position in range(count):
        chosen_src = max(
            sources,
            key=lambda s: ((position + 1) * norm_weights[s] - emitted[s], norm_weights[s], s),
        )
        idx = cursors[chosen_src]
        if idx >= len(pools[chosen_src]):
            cycles[chosen_src] += 1
            random.Random(seed + 997 * cycles[chosen_src] + hash(chosen_src) % 100003).shuffle(
                pools[chosen_src]
            )
            idx = 0
        selected.append(pools[chosen_src][idx])
        cursors[chosen_src] = idx + 1
        emitted[chosen_src] += 1

    # Shuffle lightly in local windows? Keep deterministic balanced order so every batch sees the mix.
    stats = {
        "stage": stage.name,
        "total_chunks": len(selected),
        "source_counts": dict(emitted),
        "source_ratios": {k: emitted[k] / len(selected) for k in emitted},
        "source_cycles": dict(cycles),
    }
    return selected, stats


def check_regression_gate(previous_bpb: float, current_bpb: float, max_regression_bpb: float | None) -> bool:
    """Return True if current_bpb stays within allowed regression from previous_bpb."""
    if max_regression_bpb is None:
        return True
    return (current_bpb - previous_bpb) <= max_regression_bpb
