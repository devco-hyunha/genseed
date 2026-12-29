"""Held-out Korean growth evaluation suite (beyond raw BPB)."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from ..inference.checkpoint import load_for_generation
from ..data.corpus_data import Document
from ..inference.decoding import DecodeOptions, continuation_metrics
from ..device import device_label, resolve_device
from ..train.objectives import byte_objective


DEFAULT_SUITE_PATH = Path(__file__).resolve().parent.parent.parent / "scripts" / "eval_suite_ko.jsonl"


@dataclass(frozen=True)
class EvalItem:
    id: str
    category: str
    prompt: str
    expected: str
    keywords: tuple[str, ...] = ()


def load_eval_suite(path: Path | str = DEFAULT_SUITE_PATH) -> list[EvalItem]:
    items = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            items.append(
                EvalItem(
                    id=row["id"],
                    category=row["category"],
                    prompt=row["prompt"],
                    expected=row["expected"],
                    keywords=tuple(row.get("keywords", ())),
                )
            )
    if not items:
        raise ValueError("evaluation suite is empty")
    return items


@torch.no_grad()
def run_growth_eval(model, items: list[EvalItem], *, generate_bytes: int = 48,
                    options: DecodeOptions | None = None) -> dict:
    if options is None:
        options = DecodeOptions(
            utf8=True, temperature=0.8, top_p=0.9, repetition_penalty=1.1, seed=7
        )
    previous_mode = model.training
    model.eval()
    started = perf_counter()
    by_category = defaultdict(lambda: {"loss": 0.0, "bytes": 0, "keyword_hits": 0,
                                       "keyword_total": 0, "valid_utf8": 0, "count": 0,
                                       "repetitions": []})
    results = []
    try:
        for item in items:
            prefix = item.prompt.encode("utf-8")
            doc = Document(item.prompt + item.expected, item.category, completion_start=len(prefix))
            loss, count, _ = byte_objective(model, doc.data, doc.completion_start or 1)
            item_bpb = loss.item() / count / math.log(2)
            generated = model.generate(prefix, generate_bytes, options=options)[len(prefix):]
            metrics = continuation_metrics(generated)
            text = metrics["text"]
            keyword_hit = (any(kw in text for kw in item.keywords) if item.keywords else None)
            bucket = by_category[item.category]
            bucket["loss"] += loss.item()
            bucket["bytes"] += count
            bucket["count"] += 1
            bucket["valid_utf8"] += int(metrics["valid_utf8"])
            if metrics["char_trigram_repetition"] is not None:
                bucket["repetitions"].append(metrics["char_trigram_repetition"])
            if keyword_hit is not None:
                bucket["keyword_total"] += 1
                bucket["keyword_hits"] += int(keyword_hit)
            results.append(
                {
                    "id": item.id,
                    "category": item.category,
                    "expected_bpb": item_bpb,
                    "keyword_hit": keyword_hit,
                    "valid_utf8": metrics["valid_utf8"],
                    "char_trigram_repetition": metrics["char_trigram_repetition"],
                    "continuation": text,
                }
            )
    finally:
        model.train(previous_mode)

    summary = {}
    total_loss = total_bytes = 0.0
    for category, bucket in sorted(by_category.items()):
        total_loss += bucket["loss"]
        total_bytes += bucket["bytes"]
        summary[category] = {
            "count": bucket["count"],
            "expected_bpb": bucket["loss"] / bucket["bytes"] / math.log(2),
            "keyword_hit_rate": (bucket["keyword_hits"] / bucket["keyword_total"]
                                 if bucket["keyword_total"] else None),
            "valid_utf8_rate": bucket["valid_utf8"] / bucket["count"],
            "mean_repetition": (sum(bucket["repetitions"]) / len(bucket["repetitions"])
                                if bucket["repetitions"] else None),
        }
    return {
        "overall_expected_bpb": total_loss / total_bytes / math.log(2),
        "categories": summary,
        "items": results,
        "options": asdict(options),
        "seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE_PATH)
    parser.add_argument("--bytes", type=int, default=48)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    device = resolve_device(args.device)
    model = load_for_generation(args.checkpoint, device)
    items = load_eval_suite(args.suite)
    opts = DecodeOptions(
        utf8=True, temperature=args.temperature, top_p=args.top_p,
        repetition_penalty=args.repetition_penalty, seed=args.seed,
    )
    report = run_growth_eval(model, items, generate_bytes=args.bytes, options=opts)
    report["device"] = device_label(device)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
