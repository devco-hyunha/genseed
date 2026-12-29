"""Validation and layout assembly for model configuration."""
from dataclasses import dataclass, replace
import math

from .model.block_options import QUANTIZATIONS, RECURRENCES
from .legacy_config import validate_cell_split_config
from .model.sequence import assemble, stage_edges


@dataclass(frozen=True)
class ValidatedConfig:
    unit: object
    layout: object
    dna_stages: tuple
    dna_segments: tuple
    cell_inherited: dict


def validate_config(sequence, config):
    if (config.width < 2 or config.heads < 1 or config.width % config.heads
            or (config.kv_heads is not None and
                (config.kv_heads < 1 or config.heads % config.kv_heads))
            or config.layer_loop_start < 0 or config.layer_loop_layers < 1
            or config.layer_loop_count < 1
            or not math.isfinite(config.adaptive_loop_target)
            or config.adaptive_loop_target < 0
            or (config.adaptive_loop_target > 0 and (
                config.layer_loop_count < 2
                or not 1.0 <= config.adaptive_loop_target <= config.layer_loop_count))
            or config.shared_basis_rank < 0 or config.shared_basis_rank > config.width
            or config.block_quantization not in QUANTIZATIONS
            or config.block_activation_bits not in (0, 4, 8, 16)
            or config.block_recurrence not in RECURRENCES or config.block_state_size < 1
            or config.patch_size < 1 or config.patching not in {"fixed", "entropy", "predicted", "dynamic"}
            or config.predictive_rule not in {"global", "relative", "global_fork"}
            or config.patch_boundary not in {"bytes", "unicode"}
            or (config.patch_boundary != "bytes" and config.patching != "predicted")
            or (config.patching in {"predicted", "dynamic"} and not 1 <= config.min_patch_size <= config.patch_size)
            or (not math.isfinite(config.dynamic_target_bytes) or config.dynamic_target_bytes <= 1.0)
            or (config.predictor_spec is not None and config.patching != "predicted")
            or (config.predictive_rule == "global_fork" and config.predictor_spec is not None)
            or (config.predictive_rule == "global_fork" and config.patching != "predicted")
            or config.memory not in {"none", "hash", "temporary", "both"}
            or config.hash_buckets < 1 or config.optional_limit < 0
            or not 0 <= config.route_threshold < 1 or config.saturation < 1
            or not all(math.isfinite(value) and value >= 0 for value in
                       (config.entropy_threshold, config.predictive_threshold, config.relative_threshold,
                        config.decay, config.removal_threshold, config.routing_balance_rate))):
        raise ValueError("invalid BLT configuration")

    unit = assemble(sequence, config.width, config.max_blocks)
    if (config.layer_loop_count > 1 and
            (config.layer_loop_start + config.layer_loop_layers > len(unit.stages)
             or config.dna_count != 1 or config.dna_segments or config.route_groups
             or config.router_quota or config.cell_split_mask or config.growth_experts
             or config.cell_diffusion or not config.stage_routing)):
        raise ValueError("layer looping requires an in-range layer span without grouped DNA, routing, or growth")
    slots = tuple(spec for stage in unit.stages for spec in stage)
    mask = validate_cell_split_config(config, slots)
    if config.dna_count not in {1, 2, 4, 8} or config.dna_order not in {"fixed", "variable"}:
        raise ValueError("use 1, 2, 4 or 8 DNA units and fixed or variable order")
    if config.dna_count > 1 and config.route_groups is not None:
        raise ValueError("DNA chains use per-unit routing, not global route groups")

    units = [unit.stages]
    for index in range(1, config.dna_count):
        prefix = f"dna{index}_"
        units.append(tuple(tuple(replace(spec, id=prefix + spec.id, weight=prefix + spec.weight)
                                 for spec in stage) for stage in unit.stages))
    dna_stages = tuple(units)
    inherited = {}
    if mask:
        for index, dna in enumerate(dna_stages):
            for spec, bit in zip((s for stage in dna for s in stage), mask):
                inherited[spec.id] = bool(bit if index == 0 else 1 - bit)
    dna_segments = tuple(map(tuple, config.dna_segments)) or ((config.dna_count, config.dna_order),)
    if (sum(size for size, _ in dna_segments) != config.dna_count
            or any(size < 1 or order not in {"fixed", "variable"} for size, order in dna_segments)
            or (config.dna_segments and len(dna_segments) < 2)):
        raise ValueError("invalid progressive DNA segments")

    stages = tuple(stage for dna in dna_stages for stage in dna)
    layout = replace(unit, stages=stages, edges=tuple(sorted(stage_edges(stages))))
    if config.router_quota < 0:
        raise ValueError("router quota must be nonnegative")
    if config.router_quota:
        choices = [[spec for spec in stage if spec.optional] for stage in unit.stages]
        choices = [stage for stage in choices if stage]
        if (config.optional_limit != 1 or len(choices) != 1 or len(choices[0]) < 2
                or any(spec.min_bytes != 1 for spec in choices[0])):
            raise ValueError("router quota requires one fully eligible stage of alternative blocks")
    if config.stage_routing and (config.router_quota or config.route_groups
                                 or (config.dna_count != 1 and not mask)):
        raise ValueError("stage routing requires a single DNA without grouped routing or quotas")
    groups = config.route_groups
    if groups is not None:
        if groups < 1 or len(layout.stages) % groups:
            raise ValueError("route groups must divide the number of global layers")
        if any(len(stage) != 1 or stage[0].optional for stage in layout.stages):
            raise ValueError("grouped routing needs one required layer per stage")
    return ValidatedConfig(unit, layout, dna_stages, dna_segments, inherited)


def validate_training_options(lr, limit, batch_size):
    if limit < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("training requires a positive byte budget and learning rate")
    if batch_size < 1:
        raise ValueError("batch size must be positive")
