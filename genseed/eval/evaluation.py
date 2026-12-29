"""Evaluation metrics for trained byte models."""
from collections import Counter
import math
from time import perf_counter

import torch
from torch.nn.functional import cross_entropy

from ..inference.decoding import continuation_metrics
from ..train.objectives import objective


@torch.no_grad()
def evaluate(model, documents, limit, generate_bytes=0, loop_loss_aggregation="arithmetic"):
    mode = model.training
    model.eval()
    start = perf_counter()
    loss, final_loss, size, patches, correct = 0.0, 0.0, 0, 0, 0
    loop_depths = []
    uses, memory = Counter(), Counter()
    dna_routes = Counter()
    generations = []
    try:
        for doc in documents:
            value, count, output = objective(model, doc, limit, loop_loss_aggregation)
            loss += value.item()
            size += count
            first_target = doc.completion_start or 1
            targets = output.logits.new_tensor(list(doc.data[first_target:first_target + count]),
                                              dtype=torch.long)
            final_logits = output.logits[0, first_target - 1:first_target - 1 + count]
            final_loss += cross_entropy(final_logits, targets, reduction="sum").item()
            correct += (output.logits[0, -count:].argmax(dim=-1) == targets).sum().item()
            patches += output.patches
            loop_depths.append(output.mean_loop_depth)
            uses.update(output.uses)
            dna_routes.update(dict(enumerate(output.dna_routes)))
            for stats in output.memory:
                memory.update({key: value for key, value in stats.items() if key != "peak_entries"})
                memory["peak_entries"] = max(memory["peak_entries"], stats["peak_entries"])
            if generate_bytes:
                prompt = (doc.data[:doc.completion_start] if doc.completion_start is not None
                          else doc.text[:4].encode("utf-8"))
                suffix = model.generate(prompt, generate_bytes)[len(prompt):]
                metrics = continuation_metrics(suffix)
                generations.append(dict(prompt=prompt.decode(), sample=metrics.pop("text"), **metrics,
                                        repetition=1 - len(set(suffix)) / len(suffix)))
    finally:
        model.train(mode)
    if not size or not math.isfinite(loss):
        raise FloatingPointError("evaluation needs bytes and a finite loss")
    bias_abs_max = 0.0
    for buf_name in getattr(model, "_routing_bias_names", {}).values():
        bias = getattr(model, buf_name)
        bias_abs_max = max(bias_abs_max, float(bias.detach().abs().max().item()))
    return dict(bits_per_byte=loss / size / math.log(2),
                final_bits_per_byte=final_loss / size / math.log(2),
                top1=correct / size, bytes=size, patches=patches,
                mean_loop_depth=(sum(loop_depths) / len(loop_depths) if loop_depths else 1.0),
                routing_bias_abs_max=bias_abs_max,
                dna_routes=[dna_routes[index] for index in range(model.config.dna_count)],
                uses=dict(uses), usage={key: count / patches if patches else 0
                                       for key, count in uses.items()},
                memory=dict(memory), recovery=(memory["reclaimed"] / memory["reclaim_target"]
                                                if memory["reclaim_target"] else None),
                advice_hit_rate=memory["hits"] / memory["advised"] if memory["advised"] else None,
                parameters=sum(parameter.numel() for parameter in model.parameters()),
                seconds=perf_counter() - start, generations=generations)
