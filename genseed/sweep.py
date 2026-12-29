"""Run the T21 block-group and hash-capacity comparisons on a shared corpus."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from .model.blt import BLT, Config
from .inference.checkpoint import load, save
from .data.corpus import read_rust_corpus
from .model.sequence import default_sequence
from .train.training import Trainer, check_splits, evaluate, fingerprint


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_condition(args, name, config, sequence, reference, splits, dataset):
    checkpoint = args.output / f"{name}.pt"
    timeline = args.output / f"{name}.json"
    if checkpoint.is_file():
        trainer, _ = load(checkpoint, dataset)
        if trainer.step > args.steps:
            raise ValueError(f"{name} checkpoint already exceeds requested steps")
        rows = [row for row in json.loads(timeline.read_text(encoding="utf-8"))
                if row["step"] <= trainer.step]
    else:
        torch.manual_seed(args.seed)
        model = BLT(sequence, config)
        model.load_state_dict(reference, strict=False)
        with torch.no_grad():
            for table in model.hash_tables.values():
                table.weight.zero_()
        trainer = Trainer(model, lr=args.lr, seed=args.seed, limit=args.limit,
                          batch_size=args.batch_size)
        rows = [dict(step=0, validation=evaluate(model, splits["validation"], args.limit),
                     training_seconds=0.0)]
    training_seconds = rows[-1]["training_seconds"]
    while trainer.step < args.steps:
        count = min(args.report_every - trainer.step % args.report_every, args.steps - trainer.step)
        started = perf_counter()
        trainer.train(splits["train"], count)
        training_seconds += perf_counter() - started
        validation = evaluate(trainer.model, splits["validation"], args.limit)
        rows.append(dict(step=trainer.step, validation=validation, training_seconds=training_seconds))
        write_json(timeline, rows)
        save(checkpoint, trainer, dataset)
        print(f"{name} step {trainer.step}: validation {validation['bits_per_byte']:.4f} bpb", flush=True)
    result = dict(history=rows, documents_seen=trainer.documents_seen)
    if args.test:
        result["test"] = evaluate(trainer.model, splits["test"], args.limit)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rust_corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--report-every", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=2048)
    parser.add_argument("--patch-size", type=int, default=4, help="fixed bytes per completed patch")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--tables", type=int, nargs=3, default=(10_000, 100_000, 400_000))
    parser.add_argument("--test", action="store_true", help="evaluate the final test split")
    args = parser.parse_args()
    if min(args.steps, args.report_every, args.batch_size, args.limit, args.patch_size,
           args.threads, *args.tables) < 1:
        parser.error("steps, report interval, batch size, limit, threads and table sizes must be positive")
    if len(set(args.tables)) != 3 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("use three different table sizes and a positive finite learning rate")
    torch.set_num_threads(args.threads)
    splits = read_rust_corpus(args.rust_corpus)
    sources = check_splits(splits)
    dataset = fingerprint(splits)
    manifest = dict(dataset=dataset, batch_size=args.batch_size, limit=args.limit,
                    seed=args.seed, lr=args.lr, tables=list(args.tables), patch_size=args.patch_size)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "settings.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing.setdefault("patch_size", 4)
        if existing != manifest:
            parser.error("output directory contains a sweep with different settings")
    write_json(manifest_path, manifest)
    sequence = default_sequence()
    sequence = replace(sequence, rules=tuple(replace(rule, optional=False) for rule in sequence.rules))
    config = Config(memory="temporary", route_groups=1, patch_size=args.patch_size)
    torch.manual_seed(args.seed)
    reference = BLT(sequence, config).state_dict()
    conditions = [(f"groups-{groups}", replace(config, route_groups=groups)) for groups in (1, 2, 4)]
    conditions.extend((f"hash-{buckets}", replace(config, memory="both", hash_buckets=buckets))
                      for buckets in args.tables)
    results = dict(settings=manifest, sources=sources, conditions={})
    for name, condition in conditions:
        results["conditions"][name] = run_condition(args, name, condition, sequence, reference,
                                                    splits, dataset)
        write_json(args.output / "comparison.json", results)


if __name__ == "__main__":
    main()
