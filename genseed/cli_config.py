"""Build sequence and model configuration from CLI arguments."""
from dataclasses import replace
import json

from .model.blt import Config
from .model.block_options import block_config_options
from .model.sequence import Sequence, block_sequence, default_sequence, dna_sequence


def sequence_from_args(args, parser, new_model=True):
    try:
        sequence = (Sequence.from_dict(json.loads(args.sequence.read_text(encoding="utf-8-sig")))
                    if args.sequence else block_sequence(args.layers or 4, args.blocks)
                    if args.blocks is not None and new_model else dna_sequence()
                    if args.dna_count is not None or args.dna_order is not None
                    else default_sequence(args.layers or 4))
    except ValueError as error:
        parser.error(str(error))
    if args.route_groups is not None and args.sequence is None:
        sequence = replace(sequence, rules=tuple(replace(rule, optional=False)
                                                 for rule in sequence.rules))
    return sequence


def config_from_args(args):
    dna_requested = args.dna_count is not None or args.dna_order is not None
    default_loop_count = (4 if args.sequence or (args.layers or 4) >= 8 else 1)
    loop_count = getattr(args, "layer_loop_count", None)
    loop_count = default_loop_count if loop_count is None else loop_count
    return Config(memory=args.memory, patching=args.patching, patch_size=args.patch_size,
                  entropy_threshold=args.entropy_threshold, patch_positions=args.patch_positions,
                  width=args.width, heads=args.heads, hash_buckets=args.hash_buckets or 128,
                  route_groups=args.route_groups, decoder_window=args.decoder_window or 0,
                  router_quota=args.router_quota if args.router_quota is not None else
                  (8 if dna_requested and not args.sequence else 0),
                  stage_routing=args.blocks is not None or loop_count > 1,
                  max_blocks=max(40, args.blocks or 0),
                  dna_count=args.dna_count or 1, dna_order=args.dna_order or "fixed",
                  **block_config_options(args, default_recurrence="selective_ssm",
                                         default_kv_heads=(args.heads // 2 if args.heads % 2 == 0
                                                           else args.heads),
                                         default_loop_start=2, default_loop_layers=3,
                                         default_loop_count=loop_count))
