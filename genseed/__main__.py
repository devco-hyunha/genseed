"""Train and evaluate the four-layer experiment."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import torch

from .model.blt import BLT, connect_dna
from .model.block_options import add_block_options, check_block_options
from .inference.checkpoint import load, load_for_generation, save
from .data.corpus import read_rust_corpus
from .train.lr_ranger import MIN_LR_OPTIONS
from .cli_config import config_from_args, sequence_from_args
from .cli_data import read_data
from .train.training import Trainer, check_splits, evaluate, fingerprint


def train_run(active, args, train, validation, data_id, previous, intervals):
    losses = []
    lr_trace = []
    validation_trace = []
    remaining = args.steps
    while remaining:
        steps = min([remaining, *(interval - active.step % interval for interval in intervals
                                  if interval)])
        losses.extend(active.train(train, steps, lr_trace=lr_trace))
        remaining -= steps
        if args.checkpoint and args.checkpoint_every and active.step % args.checkpoint_every == 0:
            save(args.checkpoint, active, data_id, previous)
        if args.validation_every and active.step % args.validation_every == 0:
            metrics = evaluate(active.model, validation, active.limit,
                               loop_loss_aggregation=active.loop_loss_aggregation)
            validation_trace.append(dict(step=active.step, learning_rate=active.current_lr, **metrics))
            print(f"step {active.step}: validation {metrics['bits_per_byte']:.4f} bpb "
                  f"lr={active.current_lr:.8g}", file=sys.stderr, flush=True)
    if args.checkpoint:
        save(args.checkpoint, active, data_id, previous)
    return active, previous, losses, lr_trace, validation_trace


def run_comparison(sequence, config, args, train, validation, test):
    static = replace(sequence, rules=tuple(replace(rule, optional=False, min_bytes=1)
                                           for rule in sequence.rules), edges=None)
    conditions = [("static", static, "none")]
    conditions.extend((mode, sequence, mode) for mode in ("none", "hash", "temporary", "both"))
    comparison = {}
    for name, layout, memory in conditions:
        torch.manual_seed(args.seed)
        model = BLT(layout, replace(config, memory=memory)).to(args.device)
        # Match common parameters even if an optional module changes initialization order.
        torch.manual_seed(args.seed)
        reference = BLT(static, replace(config, memory="none"))
        common = model.state_dict()
        common.update({key: value for key, value in reference.state_dict().items()
                       if key in common})
        model.load_state_dict(common)
        trainer = Trainer(model, lr=args.lr or 0.003, seed=args.seed, limit=args.limit,
                          batch_size=args.batch_size or 1, ranger=bool(args.ranger),
                          ranger_min_lr=args.ranger_min_lr, window_mode=args.train_window or "prefix",
                          loop_loss_aggregation=args.loop_loss_aggregation)
        trainer.train(train, args.steps)
        comparison[name] = evaluate(model, validation if args.skip_test else test, args.limit,
                                    generate_bytes=args.eval_generation_bytes,
                                    loop_loss_aggregation=args.loop_loss_aggregation)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = parser.add_mutually_exclusive_group()
    datasets.add_argument("--data", type=Path)
    datasets.add_argument("--rust-corpus", type=Path, help="directory of Rust project JSONL exports")
    parser.add_argument("--corpus-train-docs", type=int, default=5000)
    parser.add_argument("--corpus-eval-docs", type=int, default=40)
    parser.add_argument("--sequence", type=Path)
    parser.add_argument("--layers", type=int, help="global stages for a new model (default: 4)")
    parser.add_argument("--blocks", type=int, help="registered blocks, or target count when resuming")
    parser.add_argument("--steps", type=int, default=12, help="additional training steps")
    parser.add_argument("--limit", type=int, default=64, help="target byte budget per document")
    parser.add_argument("--train-window", choices=["prefix", "rotate"],
                        help="keep the same prefix or advance through each document by epoch")
    parser.add_argument("--batch-size", type=int, help="documents per optimizer step (default: 1)")
    parser.add_argument("--loop-loss-aggregation", choices=("arithmetic", "geometric"),
                        default="arithmetic",
                        help="aggregate repeated layer-loop cross-entropy losses (new runs only)")
    parser.add_argument("--lr", type=float, help="initial learning rate (default: 0.003)")
    parser.add_argument("--ranger", action=argparse.BooleanOptionalAction, default=None,
                        help="use the RAdam + Lookahead optimizer instead of AdamW")
    parser.add_argument("--ranger-min-lr", type=float, choices=MIN_LR_OPTIONS,
                        help="ranger lower bound (new runs default to 0.0001)")
    parser.add_argument("--growth-every", type=int, default=0)
    parser.add_argument("--validation-every", type=int, default=0, help="validate after this many steps")
    parser.add_argument("--checkpoint-every", type=int, default=0, help="save after this many steps")
    parser.add_argument("--eval-generation-bytes", type=int, default=12)
    parser.add_argument("--skip-test", action="store_true", help="report only validation metrics")
    parser.add_argument("--memory", choices=["none", "hash", "temporary", "both"], default="hash")
    parser.add_argument("--patching", choices=["fixed", "entropy"], default="fixed")
    parser.add_argument("--patch-size", type=int, default=4, help="maximum patch size in bytes")
    parser.add_argument("--entropy-threshold", type=float, default=1.5)
    parser.add_argument("--width", type=int, default=32)
    add_block_options(parser)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--hash-buckets", type=int, help="hash embedding buckets per n-gram length")
    parser.add_argument("--decoder-window", type=int, help="causal local attention window in bytes")
    parser.add_argument("--patch-positions", action="store_true",
                        help="add a learnable gain on causal patch-position encoding")
    parser.add_argument("--route-groups", type=int, help="divide the global stack into routed groups")
    parser.add_argument("--router-quota", type=int,
                        help="causal capacity per alternative block in each routing interval")
    parser.add_argument("--dna-count", type=int, choices=(1, 2, 4, 8))
    parser.add_argument("--dna-order", choices=("fixed", "variable"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoint", type=Path)
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume", action="store_true")
    continuation.add_argument("--rollback", action="store_true")
    continuation.add_argument("--init-from", type=Path,
                              help="start a new data run from saved model weights")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    intervals = (args.growth_every, args.validation_every, args.checkpoint_every)
    if min(args.steps, args.eval_generation_bytes, *intervals) < 0:
        parser.error("step counts and generation budget must be nonnegative")
    if args.growth_every:
        parser.error("--growth-every belongs to the rejected growth experiment and is unsupported")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.checkpoint_every and not args.checkpoint:
        parser.error("--checkpoint-every requires --checkpoint")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.hash_buckets is not None and args.hash_buckets < 1:
        parser.error("--hash-buckets must be positive")
    if args.decoder_window is not None and args.decoder_window < 0:
        parser.error("--decoder-window must be nonnegative")
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be positive and finite")
    continuing = args.resume or args.rollback
    if continuing and args.loop_loss_aggregation != "arithmetic":
        parser.error("--loop-loss-aggregation is only available for new runs; resume keeps its checkpoint setting")
    if args.blocks is not None and args.blocks < 1:
        parser.error("--blocks must be positive")
    if args.layers is not None and args.layers < 1:
        parser.error("--layers must be positive")
    if args.blocks is not None and (args.sequence or args.route_groups or args.router_quota
                                    or args.dna_count or args.dna_order):
        parser.error("--blocks cannot be combined with custom sequence, DNA or grouped routing options")
    if args.ranger_min_lr is not None and (args.ranger is False or (not continuing and not args.ranger)):
        parser.error("--ranger-min-lr requires an enabled ranger")
    dna_requested = args.dna_count is not None or args.dna_order is not None
    if continuing and dna_requested:
        parser.error("use --init-from to change a saved DNA chain")
    if dna_requested and args.route_groups is not None:
        parser.error("DNA chain options cannot be combined with --route-groups")
    if continuing and not args.checkpoint:
        parser.error("--resume and --rollback require --checkpoint")
    if (continuing or args.init_from) and args.compare:
        parser.error("--compare starts fresh, with matched initial seeds")
    torch.set_num_threads(args.threads)
    try:
        if args.rust_corpus is not None:
            splits = read_rust_corpus(args.rust_corpus, args.corpus_train_docs, args.corpus_eval_docs)
        else:
            splits = read_data(args.data)
        summary = check_splits(splits)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    data_id = fingerprint(splits)
    train, validation, test = (splits[key] for key in ("train", "validation", "test"))
    sequence = sequence_from_args(args, parser, new_model=not (continuing or args.init_from))
    config = config_from_args(args)
    if continuing or args.init_from:
        config = replace(config, stage_routing=False)
    torch.manual_seed(args.seed)
    previous = None
    if continuing:
        active, previous = load(args.checkpoint, data_id, args.device, rollback=args.rollback)
        if args.batch_size is not None:
            active.batch_size = args.batch_size
        if args.train_window is not None:
            active.set_window_mode(args.train_window)
        try:
            active.configure_learning_rate(lr=args.lr, ranger=args.ranger,
                                           ranger_min_lr=args.ranger_min_lr)
        except ValueError as error:
            parser.error(str(error))
    else:
        model = (load_for_generation(args.init_from, args.device) if args.init_from else
                 BLT(sequence, config).to(args.device))
        if args.init_from and dna_requested:
            model = connect_dna(model, args.dna_count or model.config.dna_count,
                                args.dna_order or model.config.dna_order)
        active = Trainer(model, lr=args.lr or 0.003,
                         seed=args.seed, limit=args.limit, batch_size=args.batch_size or 1,
                         ranger=bool(args.ranger), ranger_min_lr=args.ranger_min_lr,
                         window_mode=args.train_window or "prefix",
                         loop_loss_aggregation=args.loop_loss_aggregation)
    if continuing or args.init_from:
        try:
            check_block_options(active.model.config, args)
        except ValueError as error:
            parser.error(str(error))
    if args.hash_buckets is not None and (continuing or args.init_from):
        try:
            active.expand_hash_tables(args.hash_buckets)
        except ValueError as error:
            parser.error(str(error))
    if args.decoder_window is not None and (continuing or args.init_from):
        if active.model.config.dna_segments and args.decoder_window != active.model.config.decoder_window:
            parser.error("finish the DNA growth stage before changing the decoder")
        try:
            active.enable_decoder_window(args.decoder_window)
        except ValueError as error:
            parser.error(str(error))
    if args.blocks is not None and (continuing or args.init_from):
        if args.layers is not None and args.layers != active.model.sequence.layers:
            parser.error("changing layers during block expansion is unsupported")
        try:
            active.expand_blocks(args.blocks)
        except ValueError as error:
            parser.error(str(error))
    active, previous, losses, lr_trace, validation_trace = train_run(
        active, args, train, validation, data_id, previous, intervals)
    report = dict(data=summary, steps=active.step, train_loss=losses,
                  batch_size=active.batch_size, documents_seen=active.documents_seen,
                  train_window=active.window_mode,
                  loop_loss_aggregation=active.loop_loss_aggregation,
                  hash_buckets=active.model.config.hash_buckets,
                  dna_count=active.model.config.dna_count, dna_order=active.model.config.dna_order,
                  dna_segments=active.model.dna_segments,
                  dna_growth_gains={key: gain.detach().item()
                                    for key, gain in active.model.dna_growth_gains.items()},
                  registered_blocks=sum(map(len, active.model.layout.stages)),
                  global_stages=len(active.model.layout.stages),
                  ranger=active.ranger is not None, learning_rate=active.current_lr,
                  ranger_min_lr=active.ranger.min_lr if active.ranger is not None else None,
                  learning_rate_trace=lr_trace,
                  validation_trace=validation_trace,
                  validation=(validation_trace[-1] if validation_trace and
                              validation_trace[-1]["step"] == active.step else
                              evaluate(active.model, validation, active.limit,
                                       loop_loss_aggregation=active.loop_loss_aggregation)),
                  growth=active.history)
    if not args.skip_test:
        report["test"] = evaluate(active.model, test, active.limit,
                                  generate_bytes=args.eval_generation_bytes,
                                  loop_loss_aggregation=active.loop_loss_aggregation)
    if args.compare:
        report["comparison"] = run_comparison(sequence, config, args, train, validation, test)
        report["comparison_split"] = "validation" if args.skip_test else "test"
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
