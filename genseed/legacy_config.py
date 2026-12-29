"""Validation for legacy experimental configuration fields retained on load."""
import math


def validate_cell_split_config(config, slots):
    mask = tuple(config.cell_split_mask)
    if mask and (config.dna_count != 2 or config.dna_order != "fixed" or config.dna_segments
                 or len(slots) != len(mask) or len(slots) % 2 or set(mask) - {0, 1}
                 or sum(mask) != len(slots) // 2
                 or len({spec.weight for spec in slots}) != len(slots)
                 or config.growth_experts):
        raise ValueError("cell split needs two fixed DNA units and balanced unique slots")
    if not math.isfinite(config.cell_diffusion) or not 0 <= config.cell_diffusion <= 1:
        raise ValueError("cell diffusion must be between zero and one")
    if config.cell_diffusion and not mask:
        raise ValueError("cell diffusion requires a split mask")
    return mask
