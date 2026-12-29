"""Byte-level loss objectives for training and evaluation."""
import torch
from torch.nn.functional import cross_entropy


def objective(model, document, limit, loop_loss_aggregation="arithmetic"):
    return byte_objective(model, document.data[:limit + 1], document.completion_start or 1,
                          loop_loss_aggregation)


def byte_objective(model, data, first_target=1, loop_loss_aggregation="arithmetic"):
    if not 0 < first_target < len(data):
        raise ValueError("byte budget must include at least one target byte past the prompt")
    if loop_loss_aggregation not in {"arithmetic", "geometric"}:
        raise ValueError("loop loss aggregation must be arithmetic or geometric")
    stream = torch.tensor(list(data), dtype=torch.long, device=model.embedding.weight.device)
    output = model(stream[:-1][None])
    predictions = output.loop_logits or (output.logits,)
    path_losses = torch.stack([
        cross_entropy(logits[0, first_target - 1:], stream[first_target:], reduction="sum")
        for logits in predictions
    ])
    if loop_loss_aggregation == "geometric" and len(path_losses) > 1:
        # Aggregate per-target-byte losses in log space, then restore summed-loss scale.
        per_byte = path_losses / (len(data) - first_target)
        loss = per_byte.clamp_min(1e-12).log().mean().exp() * (len(data) - first_target)
    else:
        loss = path_losses.mean()
    if output.aux_loss is not None and model.training:
        loss = loss + 0.05 * output.aux_loss * (len(data) - first_target)
    return loss, len(data) - first_target, output


def batch_objective(model, batch, loop_loss_aggregation="arithmetic"):
    """Compute exact byte-level loss for a batch of (data, first_target) in one forward pass."""
    if not batch:
        raise ValueError("batch must be nonempty")
    if loop_loss_aggregation not in {"arithmetic", "geometric"}:
        raise ValueError("loop loss aggregation must be arithmetic or geometric")
    device = model.embedding.weight.device
    lengths = [len(data) - 1 for data, _ in batch]
    max_len = max(lengths)
    bsz = len(batch)
    tokens = torch.zeros(bsz, max_len, dtype=torch.long)
    targets = torch.full((bsz, max_len), -100, dtype=torch.long)
    target_counts = []
    for i, (data, first_target) in enumerate(batch):
        if not 0 < first_target < len(data):
            raise ValueError("byte budget must include at least one target byte past the prompt")
        seq_len = len(data) - 1
        row_bytes = torch.tensor(list(data), dtype=torch.long)
        tokens[i, :seq_len] = row_bytes[:-1]
        targets[i, first_target - 1:seq_len] = row_bytes[first_target:]
        target_counts.append(len(data) - first_target)
    tokens = tokens.to(device)
    targets = targets.to(device)
    output = model(tokens, lengths=lengths)
    predictions = output.loop_logits or (output.logits,)
    total_target_bytes = sum(target_counts)

    if len(predictions) == 1 or loop_loss_aggregation == "arithmetic":
        path_losses = torch.stack([
            cross_entropy(logits.reshape(-1, 256), targets.reshape(-1),
                          ignore_index=-100, reduction="sum")
            for logits in predictions
        ])
        loss = path_losses.mean()
    else:
        # Match per-document geometric aggregation across loop paths.
        row_losses = []
        for i, count in enumerate(target_counts):
            row_paths = torch.stack([
                cross_entropy(logits[i], targets[i], ignore_index=-100, reduction="sum")
                for logits in predictions
            ])
            per_byte = row_paths / count
            row_losses.append(per_byte.clamp_min(1e-12).log().mean().exp() * count)
        loss = torch.stack(row_losses).sum()

    with torch.no_grad():
        per_row = [
            float(cross_entropy(output.logits[i], targets[i], ignore_index=-100, reduction="sum").item())
            for i in range(bsz)
        ]

    if output.aux_loss is not None and model.training:
        loss = loss + 0.05 * output.aux_loss * total_target_bytes
    return loss, total_target_bytes, output, per_row
