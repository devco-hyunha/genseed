"""Causal patch-boundary calculation for byte inputs."""
import codecs
import math

PREDICTIVE_FORK_THRESHOLD = 0.30


def predictive_fork_scores(values, predictive_fork, first_fork):
    if predictive_fork is None or first_fork is None:
        raise ValueError("predictive fork patching requires fitted fork scores")
    return [first_fork[values[0]] if index == 0 else
            predictive_fork[(values[index - 1] << 8) | values[index]]
            for index in range(len(values))]


def patch_ends(values, config, predictive_entropy=None, first_entropy=None, next_entropies=None,
               predictive_fork=None, first_fork=None):
    ends = []
    counts = {}
    size = 0
    fork_scores = (predictive_fork_scores(values, predictive_fork, first_fork)
                   if config.predictive_rule == "global_fork" and values else None)
    unicode_boundaries = None
    if config.patching == "predicted" and config.patch_boundary == "unicode":
        decoder = codecs.getincrementaldecoder("utf-8")("strict")
        unicode_boundaries = [bool(decoder.decode(bytes((value,)), final=False)) for value in values]
    pending_boundary = False
    for index, value in enumerate(values):
        size += 1
        counts[value] = counts.get(value, 0) + 1
        boundary = size == config.patch_size
        if config.patching == "entropy" and size >= 2:
            entropy = math.log2(size) - sum(n * math.log2(n) for n in counts.values()) / size
            boundary |= entropy >= config.entropy_threshold
        if config.patching == "predicted" and size >= config.min_patch_size:
            def entropy_at(i):
                if next_entropies is not None:
                    return next_entropies[i]
                if predictive_entropy is None or first_entropy is None:
                    raise ValueError("predicted patching requires a fitted predictor")
                return predictive_entropy[(values[i - 1] << 8) | values[i]] if i else first_entropy[values[i]]

            entropy = entropy_at(index)
            if config.predictive_rule in {"global", "global_fork"}:
                boundary |= entropy >= config.predictive_threshold
            elif index:
                boundary |= entropy - entropy_at(index - 1) >= config.relative_threshold
            if config.predictive_rule == "global_fork":
                boundary |= fork_scores[index] >= PREDICTIVE_FORK_THRESHOLD
        if unicode_boundaries is not None:
            pending_boundary |= boundary
            boundary = pending_boundary and unicode_boundaries[index]
        if boundary:
            ends.append(index)
            counts.clear()
            size = 0
            pending_boundary = False
    return ends
