"""RAdam and Lookahead with smoothed gradient alignment for the global LR."""
import math

import torch


LEGACY_MIN_LR = 3e-4
MIN_LR = 1e-4
MIN_LR_OPTIONS = (MIN_LR, 1e-5)
MAX_LR = 3e-3
LOOKAHEAD_STEPS = 6
LOOKAHEAD_ALPHA = 0.5
ALGORITHM = "radam-lookahead"
ALIGNMENT_DECAY = 0.9
LR_ADAPTATION_RATE = 0.01


class Ranger(torch.optim.RAdam):
    def __init__(self, params, lr, min_lr=MIN_LR):
        super().__init__(params, lr=lr, betas=(0.95, 0.999), eps=1e-5)
        self.set_min_lr(min_lr)

    def clamp(self, lr):
        return max(self.min_lr, min(MAX_LR, lr))

    def set_min_lr(self, min_lr):
        if min_lr not in (*MIN_LR_OPTIONS, LEGACY_MIN_LR):
            raise ValueError("unsupported Ranger minimum learning rate")
        self.min_lr = min_lr
        for group in self.param_groups:
            group["lr"] = self.clamp(group["lr"])

    def configure_cosine_decay(self, total_steps, completed_steps=0, peak_lr=None):
        if total_steps < 2 or not 0 <= completed_steps < total_steps:
            raise ValueError("cosine decay requires a valid step range")
        for group in self.param_groups:
            peak = self.clamp((group["lr"] if completed_steps else MAX_LR)
                              if peak_lr is None else peak_lr)
            group["cosine_total"] = total_steps
            group["cosine_step"] = completed_steps
            group["cosine_start"] = completed_steps
            group["cosine_peak"] = peak
            group["lr"] = self.cosine_rate(group)

    def cosine_rate(self, group):
        start = group.get("cosine_start", 0)
        span = group["cosine_total"] - 1 - start
        fraction = min(1.0, (group["cosine_step"] - start) / span) if span > 0 else 1.0
        return self.min_lr + (group["cosine_peak"] - self.min_lr) * (1 + math.cos(math.pi * fraction)) / 2

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if "cosine_total" in group:
                group["lr"] = self.cosine_rate(group)
        updated = [
            parameter
            for group in self.param_groups
            for parameter in group["params"]
            if parameter.grad is not None
        ]
        initial_slow = {
            parameter: parameter.detach().clone()
            for parameter in updated
            if "slow" not in self.state.get(parameter, {})
        }
        super().step()
        for parameter in updated:
            state = self.state[parameter]
            if parameter in initial_slow:
                state["slow"] = initial_slow[parameter]
            if int(state["step"]) % LOOKAHEAD_STEPS == 0:
                slow = state["slow"]
                slow.lerp_(parameter, LOOKAHEAD_ALPHA)
                parameter.copy_(slow)

        for group in self.param_groups:
            if "cosine_total" in group:
                group["cosine_step"] = min(group["cosine_step"] + 1, group["cosine_total"] - 1)
                group["lr"] = self.cosine_rate(group)
                continue
            pair_stats = []
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                gradient = parameter.grad.detach().reshape(-1)
                previous = state.get("previous_gradient")
                if previous is not None:
                    previous = previous.reshape(-1)
                    pair_stats.append(torch.stack((
                        torch.dot(gradient, previous),
                        torch.dot(gradient, gradient),
                        torch.dot(previous, previous),
                    )))
                    state["previous_gradient"].copy_(parameter.grad)
                else:
                    state["previous_gradient"] = parameter.grad.detach().clone()

            if pair_stats:
                dot, norm, previous_norm = torch.stack(pair_stats).sum(dim=0).tolist()
                alignment = dot / math.sqrt(norm * previous_norm) if norm and previous_norm else 0.0
                alignment = max(-1.0, min(1.0, alignment))
                smoothed = (ALIGNMENT_DECAY * group.get("lr_alignment", 0.0)
                            + (1 - ALIGNMENT_DECAY) * alignment)
                group["lr_alignment"] = smoothed
                group["lr"] = self.clamp(group["lr"] * math.exp(LR_ADAPTATION_RATE * smoothed))
