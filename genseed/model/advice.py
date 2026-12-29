"""Attach request-local memory advice to model output scores."""
import torch

from .memory import RequestMemory


def apply_advice(model, values, ends, execution, hidden, logits):
    memory = RequestMemory(model.config.saturation, model.config.decay,
                           model.config.removal_threshold)
    endpoints = set(ends)
    patch = -1
    active = []
    flags = {block: mask.tolist() for block, mask in execution.items()}
    matches = {block: [] for block in model.advice}
    try:
        for position in range(len(values)):
            if position in endpoints:
                patch += 1
                active = [block for block, mask in flags.items() if mask[patch]]
            for block, byte, strength in memory.step(active, values[:position + 1]):
                matches[block].append((position, byte, strength))
    finally:
        memory.close()
    positions, choices, scores = [], [], []
    for block in sorted(matches):
        if matches[block]:
            pos, byte, strength = zip(*matches[block])
            indices = torch.tensor(pos, device=logits.device)
            gains = model.advice[block](hidden.index_select(0, indices)).sigmoid().flatten()
            positions.append(indices)
            choices.append(torch.tensor(byte, device=logits.device))
            contribution = logits.new_tensor(strength) * gains
            if block in model.dna_growth_blocks:
                contribution = contribution * model.dna_growth_gains[model.dna_growth_blocks[block]]
            scores.append(contribution)
    if scores:
        advice = torch.zeros_like(logits).index_put((torch.cat(positions), torch.cat(choices)),
                                                   torch.cat(scores), accumulate=True)
        logits = logits + advice
    return logits, memory.stats
