"""H-Net-inspired causal end-to-end dynamic chunking for byte sequences."""
import torch
from torch import nn


class DynamicChunker(nn.Module):
    """Learn causal patch boundaries jointly with the language model.

    At byte position t, boundary probability p_t depends only on local[t] and
    local[t-1] (strictly causal). Straight-through gating sends gradients from
    the patch states back into the boundary router, while a ratio-balancing
    auxiliary loss steers the mean patch length toward target_patch_bytes.
    """

    def __init__(self, width: int, target_patch_bytes: float = 5.0):
        super().__init__()
        if target_patch_bytes <= 1.0:
            raise ValueError("dynamic_target_bytes must be greater than 1.0")
        self.target_patch_bytes = float(target_patch_bytes)
        self.norm = nn.LayerNorm(width)
        self.router = nn.Linear(2 * width, 1)
        # Initialize bias near logit(1 / target_patch_bytes) for stable early patching.
        target_rate = 1.0 / self.target_patch_bytes
        init_bias = torch.logit(torch.tensor(target_rate)).item()
        nn.init.zeros_(self.router.weight)
        nn.init.constant_(self.router.bias, init_bias)

    def forward(self, local: torch.Tensor, min_patch_size: int, max_patch_size: int):
        length = local.size(0)
        if length == 0:
            return [], local.new_zeros(0), local.new_zeros(())
        normed = self.norm(local)
        prev = torch.cat((normed.new_zeros(1, normed.size(1)), normed[:-1]), dim=0)
        features = torch.cat((normed, normed - prev), dim=-1)
        probs = self.router(features).squeeze(-1).sigmoid()
        decisions = (probs.detach() >= 0.5).tolist()

        ends = []
        size = 0
        for index, trigger in enumerate(decisions):
            size += 1
            if size >= max_patch_size or (size >= min_patch_size and trigger):
                ends.append(index)
                size = 0

        target_rate = 1.0 / self.target_patch_bytes
        hard_rate = len(ends) / length
        mean_prob = probs.mean()
        # Steers both soft mean probability and hard boundary fraction toward target_rate.
        ratio_loss = (
            4.0 * (mean_prob - target_rate).square()
            + 0.25 * ((hard_rate / target_rate) * mean_prob
                      + ((1.0 - hard_rate) / (1.0 - target_rate)) * (1.0 - mean_prob))
        )
        return ends, probs, ratio_loss

    def forward_batch(self, local_batch: torch.Tensor, sizes: list[int],
                      min_patch_size: int, max_patch_size: int):
        """Batched causal chunking across [B, L, D] with a single GPU->CPU sync."""
        bsz, seq_len, width = local_batch.shape
        normed = self.norm(local_batch)
        prev = torch.cat((normed.new_zeros(bsz, 1, width), normed[:, :-1, :]), dim=1)
        features = torch.cat((normed, normed - prev), dim=-1)
        probs_batch = self.router(features).squeeze(-1).sigmoid()
        decisions_cpu = (probs_batch.detach() >= 0.5).to("cpu").tolist()

        target_rate = 1.0 / self.target_patch_bytes
        all_ends = []
        ratio_losses = []
        for row_idx, size in enumerate(sizes):
            row_decisions = decisions_cpu[row_idx][:size]
            ends = []
            run = 0
            for pos, trigger in enumerate(row_decisions):
                run += 1
                if run >= max_patch_size or (run >= min_patch_size and trigger):
                    ends.append(pos)
                    run = 0
            all_ends.append(ends)
            if size > 0:
                hard_rate = len(ends) / size
                mean_prob = probs_batch[row_idx, :size].mean()
                ratio_losses.append(
                    4.0 * (mean_prob - target_rate).square()
                    + 0.25 * ((hard_rate / target_rate) * mean_prob
                              + ((1.0 - hard_rate) / (1.0 - target_rate)) * (1.0 - mean_prob))
                )
        total_ratio_loss = (torch.stack(ratio_losses).mean() if ratio_losses
                            else local_batch.new_zeros(()))
        return all_ends, probs_batch, total_ratio_loss
