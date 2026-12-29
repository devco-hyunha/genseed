"""Train-only, smoothed byte-trigram predictor for causal patch boundaries."""
from dataclasses import replace
import random

import numpy as np
import torch


def _fork_score(probabilities):
    top_two = np.partition(probabilities, -2, axis=-1)[..., -2:]
    p1, p2 = np.maximum(top_two[..., 0], top_two[..., 1]), np.minimum(top_two[..., 0], top_two[..., 1])
    mass = np.clip(p1 + p2, 0.0, 1.0)
    ratio = np.clip(p2 / np.maximum(mass, 1e-12), 1e-7, 1.0 - 1e-7)
    binary_entropy = -(ratio * np.log2(ratio) + (1.0 - ratio) * np.log2(1.0 - ratio))
    binary_entropy = np.where(p2 > 1e-6, binary_entropy, 0.0)
    return (mass ** 2 * binary_entropy).astype(np.float32)


def fit_entropy_tables(documents, strength=32.0, include_fork=False):
    """Return H(next byte | last two bytes) and the one-byte fallback."""
    if strength <= 0:
        raise ValueError("smoothing strength must be positive")
    counts = np.zeros(256 ** 3, dtype=np.uint32)
    for start in range(0, len(documents), 1024):
        parts = [doc.data for doc in documents[start:start + 1024]]
        lengths = np.array([len(part) for part in parts], dtype=np.int64)
        data = np.frombuffer(b"".join(parts), dtype=np.uint8).astype(np.int64)
        if len(data) < 3:
            continue
        indices = (data[:-2] << 16) | (data[1:-1] << 8) | data[2:]
        valid = np.ones(len(indices), dtype=bool)
        boundaries = np.cumsum(lengths)[:-1]
        for positions in (boundaries, boundaries + 1):
            positions = positions[(positions >= 2) & (positions < len(data))]
            valid[positions - 2] = False
        np.add.at(counts, indices[valid], 1)
    counts = counts.reshape(256, 256, 256)
    if not counts.any():
        raise ValueError("at least one three-byte training sequence is required")
    bigram = counts.sum(axis=0, dtype=np.float64)
    prior = (bigram + 1.0) / (bigram.sum(axis=1, keepdims=True) + 256.0)
    first = -(prior * np.log2(prior)).sum(axis=1)
    entropy = np.empty((256, 256), dtype=np.float32)
    fork = np.empty((256, 256), dtype=np.float32) if include_fork else None
    for previous in range(256):
        row = counts[previous].astype(np.float64) + strength * prior
        probabilities = row / row.sum(axis=1, keepdims=True)
        entropy[previous] = -(probabilities * np.log2(probabilities)).sum(axis=1)
        if include_fork:
            fork[previous] = _fork_score(probabilities)
    result = (torch.from_numpy(entropy.reshape(-1)), torch.from_numpy(first.astype(np.float32)))
    if not include_fork:
        return result
    return (*result, torch.from_numpy(fork.reshape(-1)),
            torch.from_numpy(_fork_score(prior)))


def fit_model_patching(model, documents):
    if model.config.patching != "predicted" or model.predictive_entropy is None:
        raise ValueError("model must use table-based predicted patching")
    include_fork = model.config.predictive_rule == "global_fork"
    fitted = fit_entropy_tables(documents, include_fork=include_fork)
    table, first = fitted[:2]
    model.predictive_entropy.copy_(table)
    model.first_entropy.copy_(first)
    if include_fork:
        model.predictive_fork.copy_(fitted[2])
        model.first_fork.copy_(fitted[3])
    model.predictive_ready.fill_(True)


@torch.no_grad()
def calibrate_threshold(model, documents, target_bytes, sample_documents=32, seed=7):
    """Choose a threshold on training text to approximate a requested bytes/patch ratio."""
    from ..model.blt import patch_ends
    if model.config.patching != "predicted" or not model.predictive_ready.item():
        raise ValueError("calibration requires a fitted predictive patcher")
    if target_bytes <= 0 or sample_documents < 1 or not documents:
        raise ValueError("invalid calibration settings")
    sample = random.Random(seed).sample(list(documents), min(sample_documents, len(documents)))
    sequences, scores = [], []
    for document in sample:
        data = document.data[:2048]
        if not data:
            continue
        if model.entropy_predictor is not None:
            tokens = torch.tensor(list(data), dtype=torch.long, device=model.embedding.weight.device)
            entropies = model.entropy_predictor.next_entropies(tokens).cpu().numpy()
        else:
            table = model.predictive_entropy.cpu().numpy()
            first = model.first_entropy.cpu().numpy()
            entropies = np.array([first[data[0]], *(
                table[(data[i - 1] << 8) | data[i]] for i in range(1, len(data)))])
        sequences.append((data, entropies))
        scores.extend(entropies if model.config.predictive_rule in {"global", "global_fork"}
                      else np.diff(entropies))
    field = ("predictive_threshold" if model.config.predictive_rule in {"global", "global_fork"}
             else "relative_threshold")
    current = getattr(model.config, field)
    candidates = {current, 0.0, 8.0}
    if scores:
        candidates.update(float(max(0.0, value)) for value in np.quantile(scores, np.linspace(0, 1, 33)))
    best = None
    for threshold in sorted(candidates):
        config = replace(model.config, **{field: threshold})
        total = count = 0
        for data, entropies in sequences:
            ends = patch_ends(
                data, config,
                predictive_entropy=(model.predictive_entropy.cpu().numpy()
                                    if model.predictive_entropy is not None else None),
                first_entropy=(model.first_entropy.cpu().numpy()
                               if model.first_entropy is not None else None),
                next_entropies=entropies,
                predictive_fork=(model.predictive_fork.cpu().numpy()
                                 if model.predictive_fork is not None else None),
                first_fork=(model.first_fork.cpu().numpy()
                            if model.first_fork is not None else None))
            if ends:
                total += ends[-1] + 1
                count += len(ends)
        if count:
            average = total / count
            rank = (abs(average - target_bytes), abs(threshold - current))
            if best is None or rank < best[0]:
                best = (rank, threshold, average)
    if best is None:
        raise ValueError("calibration produced no complete patches")
    model.config = replace(model.config, **{field: best[1]})
    return dict(field=field, threshold=best[1], target_bytes=target_bytes,
                measured_bytes=best[2], documents=len(sequences), seed=seed)
