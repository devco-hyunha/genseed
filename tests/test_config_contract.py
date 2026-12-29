from dataclasses import asdict, fields, replace

import pytest
import torch

from genseed.model.blt import BLT, Config
from genseed.model.sequence import default_sequence, dna_sequence

torch.set_num_threads(1)

DEFAULT = default_sequence()
REQUIRED = replace(DEFAULT, rules=tuple(replace(rule, optional=False) for rule in DEFAULT.rules))
DNA = dna_sequence()
DNA_LONG_MIN = replace(DNA, rules=tuple(replace(rule, min_bytes=2) if rule.optional else rule
                                            for rule in DNA.rules))
PREDICTOR = {"kind": "mlgru", "width": 8, "heads": 2, "context": 4, "state_size": 2}

CONFIG_FIELDS = [
    "width", "heads", "patch_size", "patching", "entropy_threshold", "predictive_threshold",
    "predictive_rule", "relative_threshold", "min_patch_size", "patch_boundary", "predictor_spec",
    "max_blocks", "optional_limit", "route_threshold", "router_quota", "hash_buckets", "memory",
    "saturation", "decay", "removal_threshold", "patch_positions", "route_groups", "decoder_window",
    "dna_count", "dna_order", "dna_segments", "stage_routing", "growth_experts", "cell_split_mask",
    "cell_diffusion", "block_quantization", "block_activation_bits", "block_recurrence",
    "block_state_size", "kv_heads", "layer_loop_start", "layer_loop_layers", "layer_loop_count",
    "routing_balance_rate", "shared_basis_rank", "dynamic_target_bytes", "adaptive_loop_target",
]

CONFIG_DEFAULTS = {
    "width": 32, "heads": 4, "patch_size": 4, "patching": "fixed", "entropy_threshold": 1.5,
    "predictive_threshold": 3.5, "predictive_rule": "global", "relative_threshold": 0.5,
    "min_patch_size": 2, "patch_boundary": "bytes", "predictor_spec": None, "max_blocks": 40,
    "optional_limit": 1, "route_threshold": 0.5, "router_quota": 0, "hash_buckets": 128,
    "memory": "hash", "saturation": 32, "decay": 0.08, "removal_threshold": 0.015,
    "patch_positions": False, "route_groups": None, "decoder_window": 0, "dna_count": 1,
    "dna_order": "fixed", "dna_segments": (), "stage_routing": False, "growth_experts": (),
    "cell_split_mask": (), "cell_diffusion": 0.0, "block_quantization": "none",
    "block_activation_bits": 0, "block_recurrence": "none", "block_state_size": 4,
    "kv_heads": None, "layer_loop_start": 2, "layer_loop_layers": 3, "layer_loop_count": 1,
    "routing_balance_rate": 0.0, "shared_basis_rank": 0, "dynamic_target_bytes": 5.0,
    "adaptive_loop_target": 0.0,
}

ALLOWED = [
    pytest.param(DEFAULT, {}, id="fixed"),
    pytest.param(DEFAULT, {"patching": "entropy"}, id="entropy"),
    pytest.param(DEFAULT, {"patching": "predicted"}, id="predicted-table"),
    pytest.param(DEFAULT, {"patching": "predicted", "patch_boundary": "unicode"}, id="predicted-unicode"),
    pytest.param(DEFAULT, {"patching": "predicted", "predictive_rule": "relative"}, id="predicted-relative"),
    pytest.param(DEFAULT, {"patching": "predicted", "min_patch_size": 1}, id="predicted-min-patch-1"),
    pytest.param(DEFAULT, {"patching": "predicted", "min_patch_size": 4}, id="predicted-min-patch-4"),
    pytest.param(DEFAULT, {"patching": "predicted", "patch_size": 1, "min_patch_size": 1},
                 id="predicted-patch-size-1"),
    pytest.param(DEFAULT, {"patching": "predicted", "predictor_spec": PREDICTOR}, id="predicted-neural"),
    pytest.param(DEFAULT, {"memory": "none"}, id="memory-none"),
    pytest.param(DEFAULT, {"memory": "temporary"}, id="memory-temporary"),
    pytest.param(DEFAULT, {"memory": "both"}, id="memory-both"),
    pytest.param(DEFAULT, {"stage_routing": True}, id="stage-routing"),
    pytest.param(DNA, {"router_quota": 1}, id="router-quota-1"),
    pytest.param(DNA, {"router_quota": 2}, id="router-quota-2"),
    pytest.param(REQUIRED, {"route_groups": 1}, id="route-groups-1"),
    pytest.param(REQUIRED, {"route_groups": 2}, id="route-groups-2"),
    pytest.param(REQUIRED, {"route_groups": 4}, id="route-groups-4"),
    pytest.param(DEFAULT, {"dna_count": 1}, id="dna-1"),
    pytest.param(DEFAULT, {"dna_count": 2}, id="dna-2"),
    pytest.param(DEFAULT, {"dna_count": 4}, id="dna-4"),
    pytest.param(DEFAULT, {"dna_count": 8}, id="dna-8"),
    pytest.param(DEFAULT, {"dna_count": 4, "dna_order": "variable"}, id="dna-variable"),
    pytest.param(DEFAULT, {"dna_count": 4, "dna_segments": ((2, "fixed"), (2, "variable"))},
                 id="dna-segments"),
    pytest.param(DEFAULT, {"dna_count": 2, "cell_split_mask": (0, 1, 0, 1)}, id="cell-mask-alternating"),
    pytest.param(DEFAULT, {"dna_count": 2, "cell_split_mask": (1, 1, 0, 0)}, id="cell-mask-contiguous"),
    pytest.param(DEFAULT, {"dna_count": 2, "cell_split_mask": (0, 1, 0, 1), "cell_diffusion": 0.2},
                 id="cell-diffusion"),
    pytest.param(DEFAULT, {"dna_count": 2, "cell_split_mask": (0, 1, 0, 1), "cell_diffusion": 1.0},
                 id="cell-diffusion-1"),
    pytest.param(DEFAULT, {"block_quantization": "none", "block_activation_bits": 0},
                 id="block-precision-none"),
    pytest.param(DEFAULT, {"block_quantization": "ternary_mean", "block_activation_bits": 8},
                 id="block-precision-mean"),
    pytest.param(DEFAULT, {"block_quantization": "ternary_median", "block_activation_bits": 16},
                 id="block-precision-median"),
    pytest.param(DEFAULT, {"block_activation_bits": 4}, id="block-activation-4"),
    pytest.param(DEFAULT, {"block_recurrence": "mlgru", "block_state_size": 2}, id="recurrence-mlgru"),
    pytest.param(DEFAULT, {"block_recurrence": "rg_lru", "block_state_size": 2}, id="recurrence-rg-lru"),
    pytest.param(DEFAULT, {"block_recurrence": "gated_delta", "block_state_size": 2},
                 id="recurrence-gated-delta"),
    pytest.param(DEFAULT, {"block_recurrence": "selective_ssm", "block_state_size": 1},
                 id="recurrence-selective-ssm"),
    pytest.param(DEFAULT, {"decoder_window": 3}, id="decoder-window"),
    pytest.param(DEFAULT, {"patch_positions": True}, id="patch-positions"),
    pytest.param(DEFAULT, {"width": 2, "heads": 2}, id="width-2-heads-2"),
    pytest.param(DEFAULT, {"max_blocks": 4}, id="max-blocks-4"),
    pytest.param(DEFAULT, {"hash_buckets": 1}, id="hash-buckets-1"),
    pytest.param(DEFAULT, {"saturation": 1}, id="saturation-1"),
    pytest.param(DEFAULT, {"optional_limit": 0}, id="optional-limit-0"),
    pytest.param(DEFAULT, {"route_threshold": 0}, id="route-threshold-0"),
    pytest.param(DEFAULT, {"route_threshold": 0.999}, id="route-threshold-0.999"),
    pytest.param(DEFAULT, {"entropy_threshold": 0, "predictive_threshold": 0, "relative_threshold": 0,
                           "decay": 0, "removal_threshold": 0}, id="thresholds-zero"),
    pytest.param(DEFAULT, {"patch_size": 1}, id="patch-size-1"),
]

REJECTED = [
    pytest.param(DEFAULT, {"width": 1, "heads": 1}, id="width-1"),
    pytest.param(DEFAULT, {"width": 8, "heads": 0}, id="heads-0"),
    pytest.param(DEFAULT, {"width": 7, "heads": 2}, id="width-heads-divisibility"),
    pytest.param(DEFAULT, {"width": 2, "heads": 4}, id="width-2-heads-4"),
    pytest.param(DEFAULT, {"block_quantization": "int8"}, id="block-quantization-invalid"),
    pytest.param(DEFAULT, {"block_activation_bits": 2}, id="block-activation-invalid"),
    pytest.param(DEFAULT, {"block_recurrence": "lstm"}, id="block-recurrence-invalid"),
    pytest.param(DEFAULT, {"block_recurrence": "rg_lru", "block_state_size": 0}, id="block-state-size-0"),
    pytest.param(DEFAULT, {"patch_size": 0}, id="patch-size-0"),
    pytest.param(DEFAULT, {"patching": "magic"}, id="patching-invalid"),
    pytest.param(DEFAULT, {"predictive_rule": "local"}, id="predictive-rule-invalid"),
    pytest.param(DEFAULT, {"patch_boundary": "utf8"}, id="patch-boundary-invalid"),
    pytest.param(DEFAULT, {"patch_boundary": "unicode"}, id="unicode-boundary-with-fixed"),
    pytest.param(DEFAULT, {"patching": "entropy", "patch_boundary": "unicode"},
                 id="unicode-boundary-with-entropy"),
    pytest.param(DEFAULT, {"patching": "predicted", "min_patch_size": 0}, id="predicted-min-patch-0"),
    pytest.param(DEFAULT, {"patching": "predicted", "min_patch_size": 5}, id="predicted-min-patch-too-large"),
    pytest.param(DEFAULT, {"predictor_spec": PREDICTOR}, id="predictor-with-fixed"),
    pytest.param(DEFAULT, {"memory": "all"}, id="memory-invalid"),
    pytest.param(DEFAULT, {"hash_buckets": 0}, id="hash-buckets-0"),
    pytest.param(DEFAULT, {"optional_limit": -1}, id="optional-limit-negative"),
    pytest.param(DEFAULT, {"route_threshold": -0.1}, id="route-threshold-negative"),
    pytest.param(DEFAULT, {"route_threshold": 1.0}, id="route-threshold-one"),
    pytest.param(DEFAULT, {"saturation": 0}, id="saturation-0"),
    pytest.param(DEFAULT, {"entropy_threshold": -0.1}, id="entropy-threshold-negative"),
    pytest.param(DEFAULT, {"predictive_threshold": -0.1}, id="predictive-threshold-negative"),
    pytest.param(DEFAULT, {"relative_threshold": -0.1}, id="relative-threshold-negative"),
    pytest.param(DEFAULT, {"decay": -0.1}, id="decay-negative"),
    pytest.param(DEFAULT, {"removal_threshold": -0.1}, id="removal-threshold-negative"),
    pytest.param(DEFAULT, {"entropy_threshold": float("inf")}, id="entropy-threshold-infinite"),
    pytest.param(DEFAULT, {"decay": float("nan")}, id="decay-nan"),
    pytest.param(DEFAULT, {"max_blocks": 3}, id="max-blocks-too-small"),
    pytest.param(DEFAULT, {"dna_count": 0}, id="dna-count-0"),
    pytest.param(DEFAULT, {"dna_count": 3}, id="dna-count-3"),
    pytest.param(DEFAULT, {"dna_order": "random"}, id="dna-order-invalid"),
    pytest.param(DEFAULT, {"dna_count": 2, "route_groups": 2}, id="dna-with-route-groups"),
    pytest.param(REQUIRED, {"route_groups": 0}, id="route-groups-0"),
    pytest.param(REQUIRED, {"route_groups": 3}, id="route-groups-does-not-divide"),
    pytest.param(DEFAULT, {"route_groups": 2}, id="route-groups-optional-stage"),
    pytest.param(DNA, {"route_groups": 2}, id="route-groups-multiple-optional-blocks"),
    pytest.param(DEFAULT, {"router_quota": -1}, id="router-quota-negative"),
    pytest.param(DEFAULT, {"router_quota": 1}, id="router-quota-without-alternatives"),
    pytest.param(DNA, {"router_quota": 1, "optional_limit": 0}, id="router-quota-optional-limit-0"),
    pytest.param(DNA, {"router_quota": 1, "optional_limit": 2}, id="router-quota-optional-limit-2"),
    pytest.param(DNA_LONG_MIN, {"router_quota": 1}, id="router-quota-min-bytes-not-one"),
    pytest.param(DNA, {"stage_routing": True, "router_quota": 1}, id="stage-routing-with-quota"),
    pytest.param(REQUIRED, {"stage_routing": True, "route_groups": 2}, id="stage-routing-with-groups"),
    pytest.param(DEFAULT, {"stage_routing": True, "dna_count": 2}, id="stage-routing-with-multiple-dna"),
    pytest.param(DEFAULT, {"dna_count": 4, "dna_segments": ((1, "fixed"), (2, "fixed"))},
                 id="dna-segments-sum-mismatch"),
    pytest.param(DEFAULT, {"dna_count": 4, "dna_segments": ((4, "fixed"),)},
                 id="dna-segments-single-segment"),
    pytest.param(DEFAULT, {"dna_count": 4, "dna_segments": ((2, "fixed"), (2, "random"))},
                 id="dna-segments-order-invalid"),
    pytest.param(DEFAULT, {"dna_count": 4, "dna_segments": ((0, "fixed"), (4, "fixed"))},
                 id="dna-segments-size-zero"),
    pytest.param(DEFAULT, {"dna_count": 2, "cell_split_mask": (0, 1)}, id="cell-mask-length"),
    pytest.param(DEFAULT, {"dna_count": 2, "cell_split_mask": (1, 0, 0, 0)}, id="cell-mask-sum"),
    pytest.param(DEFAULT, {"dna_count": 2, "cell_split_mask": (0, 2, 0, 2)}, id="cell-mask-values"),
    pytest.param(DEFAULT, {"dna_count": 1, "cell_split_mask": (0, 1, 0, 1)}, id="cell-mask-single-dna"),
    pytest.param(DEFAULT, {"dna_count": 2, "dna_order": "variable", "cell_split_mask": (0, 1, 0, 1)},
                 id="cell-mask-variable-order"),
    pytest.param(DEFAULT, {"dna_count": 2, "dna_segments": ((1, "fixed"), (1, "fixed")),
                           "cell_split_mask": (0, 1, 0, 1)}, id="cell-mask-with-segments"),
    pytest.param(DEFAULT, {"dna_count": 2, "cell_split_mask": (0, 1, 0, 1), "growth_experts": ("assist",)},
                 id="cell-mask-with-growth-experts"),
    pytest.param(DEFAULT, {"cell_diffusion": 0.2}, id="cell-diffusion-without-mask"),
    pytest.param(DEFAULT, {"dna_count": 2, "cell_split_mask": (0, 1, 0, 1), "cell_diffusion": -0.1},
                 id="cell-diffusion-negative"),
    pytest.param(DEFAULT, {"dna_count": 2, "cell_split_mask": (0, 1, 0, 1), "cell_diffusion": 1.1},
                 id="cell-diffusion-too-large"),
    pytest.param(DEFAULT, {"dna_count": 2, "cell_split_mask": (0, 1, 0, 1), "cell_diffusion": float("nan")},
                 id="cell-diffusion-nan"),
    pytest.param(DEFAULT, {"decoder_window": -1}, id="decoder-window-negative"),
]


def build_config(**overrides):
    values = {"width": 8, "heads": 2}
    values.update(overrides)
    return Config(**values)


def test_config_fields_defaults_and_serialization_are_frozen():
    assert [field.name for field in fields(Config)] == CONFIG_FIELDS
    assert len(fields(Config)) == 42
    serialized = asdict(Config())
    assert list(serialized) == CONFIG_FIELDS
    assert serialized == CONFIG_DEFAULTS
    assert Config(**serialized) == Config()


@pytest.mark.parametrize("sequence, overrides", ALLOWED)
def test_allowed_config_combinations(sequence, overrides):
    config = build_config(**overrides)
    network = BLT(sequence, config)
    assert network.config == config
    assert list(network.state_dict())


@pytest.mark.parametrize("sequence, overrides", REJECTED)
def test_rejected_config_combinations(sequence, overrides):
    with pytest.raises(ValueError):
        BLT(sequence, build_config(**overrides))
