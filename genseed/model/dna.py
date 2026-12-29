"""DNA chain connection and initialization helpers."""
from dataclasses import replace


def connect_dna(source, count, order, *, progressive=True):
    """Append DNA without disturbing the trained path at initialization."""
    from .blt import BLT

    if count < source.config.dna_count:
        raise ValueError("cannot remove trained DNA units when connecting a checkpoint")
    previous = source.config.dna_count
    segments = source.config.dna_segments
    if count > previous and progressive:
        segments = source.dna_segments + ((count - previous, order),)
    if segments and not progressive:
        raise ValueError("direct connection cannot replace a progressive chain")
    if segments and count == previous and order != source.config.dna_order:
        raise ValueError("the order of trained DNA segments cannot be changed")
    config = replace(source.config, dna_count=count, dna_order=order, dna_segments=segments)
    target = BLT(source.sequence, config).to(source.embedding.weight)
    original = source.state_dict()
    target_state = target.state_dict()
    mapping = {}
    base_slots = tuple(spec for stage in target.dna_stages[0] for spec in stage)
    for dna in target.dna_stages:
        slots = tuple(spec for stage in dna for spec in stage)
        for spec, base in zip(slots, base_slots):
            prefixes = ((f"blocks.{spec.weight}.", f"blocks.{base.weight}."),
                        (f"routers.{spec.id}.", f"routers.{base.id}."),
                        (f"advice.{spec.id}.", f"advice.{base.id}."))
            for target_prefix, source_prefix in prefixes:
                for name in target_state:
                    if name.startswith(target_prefix):
                        mapping[name] = source_prefix + name[len(target_prefix):]
    inherited = {}
    for name in target_state:
        if name in original:
            inherited[name] = original[name]
        elif name.startswith("dna_growth_gains."):
            inherited[name] = target.dna_growth_gains[name.rsplit(".", 1)[1]].detach()
        else:
            inherited[name] = original[mapping[name]]
    target.load_state_dict(inherited)
    return target
