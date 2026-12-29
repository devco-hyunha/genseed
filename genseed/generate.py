"""Generate byte continuations directly from a saved checkpoint."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from .inference.checkpoint import load_for_generation
from .bundle import load_bundle, tensor_bytes
from .inference.decoding import DecodeOptions, continuation_metrics
from .device import device_label, is_cuda, resolve_device, synchronize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--bytes", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--raw-bytes", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--dna-count", type=int, choices=(1, 2, 4, 8),
                        help="load this packaged DNA level")
    parser.add_argument("--weight-budget-mib", type=float,
                        help="load the largest packaged level that fits this weight-only budget")
    args = parser.parse_args()
    if args.threads < 1 or args.bytes < 0 or any(not prompt for prompt in args.prompt):
        parser.error("provide nonempty prompts, a nonnegative byte budget and positive thread count")
    try:
        options = DecodeOptions(not args.raw_bytes, args.temperature, args.top_k, args.seed,
                                top_p=args.top_p, repetition_penalty=args.repetition_penalty)
    except ValueError as error:
        parser.error(str(error))
    torch.set_num_threads(args.threads)
    if args.weight_budget_mib is not None and (
        not math.isfinite(args.weight_budget_mib) or args.weight_budget_mib <= 0
    ):
        parser.error("--weight-budget-mib must be positive and finite")
    budget = int(args.weight_budget_mib * 1024**2) if args.weight_budget_mib is not None else None
    device = resolve_device(args.device)
    if is_cuda(device):
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    if args.checkpoint.is_dir():
        model, runtime = load_bundle(args.checkpoint, device, dna_count=args.dna_count,
                                     max_weight_bytes=budget)
    else:
        if args.dna_count is not None or budget is not None:
            parser.error("DNA level selection requires a bundle directory")
        model = load_for_generation(args.checkpoint, device)
        runtime = dict(dna_count=model.config.dna_count,
                       weight_bytes=tensor_bytes(model.state_dict().values()))
    synchronize(device)
    runtime.update(device=device_label(device), load_seconds=perf_counter() - started)
    outputs = []
    started = perf_counter()
    for prompt in args.prompt:
        prefix = prompt.encode("utf-8")
        suffix = model.generate(prefix, args.bytes, options=options)[len(prefix):]
        metrics = continuation_metrics(suffix)
        outputs.append(dict(prompt=prompt, continuation=metrics.pop("text"), **metrics))
    synchronize(device)
    if is_cuda(device):
        runtime["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    runtime["generation_seconds"] = perf_counter() - started
    print(json.dumps(dict(options=asdict(options), runtime=runtime, generations=outputs), indent=2))


if __name__ == "__main__":
    main()
