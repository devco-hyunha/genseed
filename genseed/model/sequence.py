"""Compile ordered sequence rules into a bounded, forward-only patch graph."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Rule:
    id: str
    kind: str = "context"
    start: int = 0
    stop: int | None = None
    every: int = 1
    optional: bool = False
    min_bytes: int = 1
    shared: bool = False
    combine: str = "append"
    width: int | None = None


@dataclass(frozen=True)
class Sequence:
    rules: tuple[Rule, ...]
    layers: int = 4
    version: int = 1
    edges: tuple[tuple[str, str], ...] | None = None

    def reversed(self):
        return replace(self, rules=self.rules[::-1])

    def to_dict(self):
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        edges = data.get("edges")
        return cls(tuple(Rule(**rule) for rule in data["rules"]),
                   data.get("layers", 4), data.get("version", 1),
                   None if edges is None else tuple(map(tuple, edges)))


def default_sequence(layers=4):
    if layers < 3:
        raise ValueError("default sequence needs at least three layers")
    return Sequence((Rule("context", stop=layers - 2),
                     Rule("assist", start=layers - 2, stop=layers - 1, optional=True),
                     Rule("finish", start=layers - 1)), layers)


def dna_sequence():
    sequence = default_sequence()
    alternatives = tuple(Rule(f"assist_{index:02d}", start=2, stop=3, optional=True)
                         for index in (1, 2))
    return replace(sequence, rules=sequence.rules[:2] + alternatives + sequence.rules[2:])


def block_sequence(layers, blocks, attention_every=1):
    if layers < 4 or blocks < layers or attention_every < 1:
        raise ValueError("block layout requires at least four layers, one block per layer, and positive attention stride")
    def kind_for(layer):
        if attention_every == 1 or layer == 0 or layer == layers - 1 or layer % attention_every == 0:
            return "context"
        return "feedforward"

    rules = [Rule("input", kind=kind_for(0), start=0, stop=1),
             Rule("context", kind=kind_for(1), start=1, stop=2)]
    stage_layers = list(range(2, layers - 1))
    base_count, remainder = divmod(blocks - 3, len(stage_layers))
    priority = (
        sorted(stage_layers, key=lambda layer: (kind_for(layer) != "context", layer))
        if attention_every > 1 and remainder
        else stage_layers
    )
    bonus_layers = set(priority[:remainder])
    for layer in stage_layers:
        count = base_count + (1 if layer in bonus_layers else 0)
        layer_kind = kind_for(layer)
        rules.extend(Rule(f"expert_{layer}_{index}", kind=layer_kind, start=layer, stop=layer + 1,
                          optional=True) for index in range(count))
    rules.append(Rule("finish", kind=kind_for(layers - 1), start=layers - 1, stop=layers))
    return Sequence(tuple(rules), layers)

from .layout import Block, Layout, assemble, stage_edges
