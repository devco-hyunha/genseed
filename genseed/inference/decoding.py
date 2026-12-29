"""Byte selection with optional UTF-8 constraints and seeded sampling."""
from dataclasses import dataclass
import math

import torch


def continuation_metrics(suffix):
    text = suffix.decode("utf-8", errors="replace")
    trigrams = list(zip(text, text[1:], text[2:]))
    return dict(text=text, valid_utf8=text.encode("utf-8") == suffix,
                hangul=sum("\uac00" <= char <= "\ud7a3" for char in text),
                char_trigram_repetition=(1 - len(set(trigrams)) / len(trigrams)
                                         if trigrams else None))


@dataclass(frozen=True)
class DecodeOptions:
    utf8: bool = True
    temperature: float = 0.0
    top_k: int = 0
    seed: int = 7
    entropy_adaptive: bool = False
    entropy_target_bits: float = 3.0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    repetition_window: int = 64

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if not 0 <= self.top_k <= 256:
            raise ValueError("top-k must be between 0 and 256")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1.0:
            raise ValueError("top-p must be in (0, 1]")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty < 1.0:
            raise ValueError("repetition penalty must be finite and >= 1.0")
        if self.repetition_window < 1:
            raise ValueError("repetition window must be positive")
        if not math.isfinite(self.entropy_target_bits) or self.entropy_target_bits <= 0:
            raise ValueError("entropy target must be positive")
        if self.entropy_adaptive and self.temperature <= 0:
            raise ValueError("entropy adaptation requires positive temperature")


class ByteSelector:
    def __init__(self, prompt, options):
        self.options = options
        if options.utf8:
            prompt.decode("utf-8", errors="strict")
        self.pending = 0
        self.low, self.high = 0x80, 0xBF
        self.history = bytearray(prompt[-options.repetition_window:])
        self.generator = torch.Generator(device="cpu").manual_seed(options.seed)

    def select(self, logits, remaining):
        if self.options.repetition_penalty > 1.0 and self.history and not self.pending:
            logits = logits.clone()
            seen = set(self.history[-self.options.repetition_window:])
            if seen:
                indices = torch.tensor(sorted(seen), dtype=torch.long, device=logits.device)
                selected_logits = logits.index_select(0, indices)
                penalty = self.options.repetition_penalty
                adjusted = torch.where(selected_logits > 0,
                                       selected_logits / penalty,
                                       selected_logits * penalty)
                logits.index_copy_(0, indices, adjusted)
        offset = 0
        if self.options.utf8:
            if self.pending:
                offset = self.low
                logits = logits[self.low:self.high + 1]
            else:
                legal = torch.zeros(256, dtype=torch.bool, device=logits.device)
                legal[:0x80] = True
                if remaining >= 2:
                    legal[0xC2:0xE0] = True
                if remaining >= 3:
                    legal[0xE0:0xF0] = True
                if remaining >= 4:
                    legal[0xF0:0xF5] = True
                logits = logits.masked_fill(~legal, -torch.inf)
        if not self.options.temperature:
            byte = logits.argmax().item() + offset
        else:
            temperature = self.options.temperature
            if self.options.entropy_adaptive:
                probabilities = logits.softmax(0)
                entropy = torch.special.entr(probabilities).sum().item() / math.log(2)
                scale = max(0.5, min(1.5, math.sqrt(entropy / self.options.entropy_target_bits)))
                temperature *= scale
            count = self.options.top_k
            if count and count < len(logits):
                scores, indices = logits.topk(count)
            else:
                scores, indices = logits, None
            probabilities = ((scores - scores.max()) / temperature).softmax(0).cpu()
            if self.options.top_p < 1.0:
                sorted_probs, sorted_order = probabilities.sort(descending=True)
                cumulative = sorted_probs.cumsum(0)
                keep = cumulative <= self.options.top_p
                keep[0] = True
                if keep.sum() < len(sorted_probs) and cumulative[keep.sum() - 1] < self.options.top_p:
                    keep[keep.sum()] = True
                filtered = sorted_probs * keep.to(sorted_probs.dtype)
                filtered = filtered / filtered.sum()
                pick = torch.multinomial(filtered, 1, generator=self.generator).item()
                selected = sorted_order[pick].item()
            else:
                selected = torch.multinomial(probabilities, 1, generator=self.generator).item()
            byte = (indices[selected].item() if indices is not None else selected) + offset
        self.history.append(byte)
        if len(self.history) > self.options.repetition_window:
            del self.history[:-self.options.repetition_window]
        if self.options.utf8:
            self.observe(byte)
        return byte

    def observe(self, byte):
        self.low, self.high = 0x80, 0xBF
        if self.pending:
            self.pending -= 1
        elif byte >= 0xC2:
            if byte < 0xE0:
                self.pending = 1
            elif byte < 0xF0:
                self.pending = 2
                if byte == 0xE0:
                    self.low = 0xA0
                elif byte == 0xED:
                    self.high = 0x9F
            else:
                self.pending = 3
                if byte == 0xF0:
                    self.low = 0x90
                elif byte == 0xF4:
                    self.high = 0x8F
