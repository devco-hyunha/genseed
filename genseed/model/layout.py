"""Compile ordered sequence rules into a bounded, forward-only patch graph."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Block:
    id: str
    weight: str
    kind: str
    optional: bool
    min_bytes: int


@dataclass(frozen=True)
class Layout:
    stages: tuple[tuple[Block, ...], ...]
    edges: tuple[tuple[str, str], ...]
    rules: tuple


def stage_edges(stages):
    boundaries = [("start",)]
    for index, stage in enumerate(stages):
        nodes = tuple(block.id for block in stage)
        if all(block.optional for block in stage):
            nodes += (f"skip:{index}",)
        boundaries.append(nodes)
    boundaries.append(("end",))
    return {(a, b) for left, right in zip(boundaries, boundaries[1:]) for a in left for b in right}


def assemble(sequence, width, budget):
    if sequence.version != 1 or sequence.layers < 1 or sequence.layers > budget:
        raise ValueError("unsupported sequence version or layer budget")
    stages = [[] for _ in range(sequence.layers)]
    seen = set()
    for rule in sequence.rules:
        if not rule.id.isidentifier() or rule.id in seen:
            raise ValueError(f"invalid or duplicate rule ID {rule.id!r}")
        seen.add(rule.id)
        stop = sequence.layers if rule.stop is None else rule.stop
        if not 0 <= rule.start < stop <= sequence.layers or rule.every < 1:
            raise ValueError(f"invalid range for {rule.id}")
        if (rule.kind not in {"context", "feedforward"} or rule.width not in {None, width}
                or rule.combine not in {"append", "replace"} or rule.min_bytes < 1
                or (not rule.optional and rule.min_bytes != 1)):
            raise ValueError(f"invalid block contract for {rule.id}")
        slots = range(rule.start, stop, rule.every)
        for layer in slots:
            block_id = rule.id if len(slots) == 1 else f"{rule.id}:{layer}"
            block = Block(block_id, rule.id if rule.shared else block_id,
                          rule.kind, rule.optional, rule.min_bytes)
            if rule.combine == "replace":
                stages[layer].clear()
            stages[layer].append(block)
    if any(not stage for stage in stages) or sum(map(len, stages)) > budget:
        raise ValueError("empty stage or block budget exceeded")
    required = stage_edges(stages)
    edges = required if sequence.edges is None else set(sequence.edges)
    if edges != required:
        raise ValueError("edges must connect adjacent stages and preserve every required route")
    return Layout(tuple(map(tuple, stages)), tuple(sorted(edges)), sequence.rules)
