# Segment Chain Count & Order Comparison

**Language:** [한국어](../SEGMENT_CHAIN_COMPARISON.md) | English

## 1. Experimental Setup

This study compares chaining 1, 2, 4, and 8 six-block segments at `width=64`. Each segment contains 2 context blocks, 1 routing stage selecting among 3 auxiliary blocks, and 1 finishing block. All segments share the byte encoder and decoder, while each segment independently manages its auxiliary block quota.

- **`fixed` order**: Every patch traverses all segments in the same sequence.
- **`variable` order**: Selects the starting segment via `(completed_patch_byte_sum % segment_count)` and traverses the remaining segments cyclically. Patches with the same starting segment share global attention context. Start selection is a deterministic causal rule.

Shared weights and the first segment were inherited from a 30,000-step 6-block checkpoint, and additional segments were initialized from the first segment. Each condition ran 100 steps with a fresh AdamW optimizer, 2,048 bytes/doc, batch size 1, and fixed learning rate `0.0003` (204,800 predicted bytes) over the exact same document sequence.

## 2. Direct Chaining Results (8 Conditions)

Loss is reported in `bits/byte` (lower is better). In this pilot, added segments participated directly in the forward pass from step 0.

| Segments | Order | Blocks | Parameters | General Val | Literature Val | General Test | Literature Test | Train Time |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | fixed | 6 | 656,777 | 2.02112 | 2.22223 | 1.99342 | 2.13568 | 16.0s |
| 1 | variable | 6 | 656,777 | 2.02112 | 2.22223 | 1.99342 | 2.13568 | 19.7s |
| 2 | fixed | 12 | 858,194 | 2.02547 | 2.22594 | 1.99723 | 2.13590 | 31.0s |
| 2 | variable | 12 | 858,194 | 2.02542 | 2.22573 | 1.99723 | 2.13567 | 30.2s |
| 4 | fixed | 24 | 1,261,028 | 2.05566 | 2.25460 | 2.02201 | 2.15821 | 43.3s |
| 4 | variable | 24 | 1,261,028 | 2.05501 | 2.25350 | 2.02134 | 2.15755 | 47.4s |
| 8 | fixed | 48 | 2,066,696 | 2.17285 | 2.37466 | 2.12395 | 2.26309 | 67.9s |
| 8 | variable | 48 | 2,066,696 | 2.17036 | 2.37003 | 2.12147 | 2.26070 | 98.2s |

### Observations

- Chaining, training, and checkpointing worked reliably up to 8 segments (~2.07M parameters).
- However, activating cloned segments immediately disrupted baseline predictions: within a 100-step budget, larger chains degraded both BPB and repetition (mean character 3-gram repetition across 4 prompts: 1 segment `0.0%` → 2 segments `1.9%` → 4 segments `39.6%` → 8 segments `49.0–50.3%`).
- `variable` order achieved slightly lower BPB than `fixed` at 2/4/8 segments, though it conflates order variation with attention-context partitioning on a single seed and small eval set.

## 3. Prediction-Preserving 1→2 Progressive Expansion

To prevent initial degradation, `--init-from` expansion was updated to **freeze the existing chain and initialize the new segment's residual connection gate at 0**.

From the same 30,000-step checkpoint, two conditions ran for 1,000 steps (fresh AdamW, fixed `0.0003`, 2,048 bytes/doc; 640 educational, 160 wiki, 200 fiction documents):

| Condition | General Val bits/byte | Literature Val bits/byte | Train Time | Mean Char 3-gram Repetition |
| --- | ---: | ---: | ---: | ---: |
| Shared starting point | 2.054802 | 2.172156 | — | — |
| 1 segment (full update) | 2.022571 | 2.151508 | 191.4s | 0.625% |
| 1→2 expansion (base frozen) | 2.054758 | 2.172061 | 198.2s | 1.316% |

### Takeaways

- Maximum logit difference immediately after expansion on a 2,048-byte input was `0`, confirming **exact prediction preservation**.
- The new connection gate grew stably to `0.05563` by step 1,000, but under a 1,000-step budget the frozen-base expansion did not match the validation loss reduction of continuing full-model training on the 1-segment baseline.
- Exporting the expanded checkpoint via `genseed.bundle` verified that loading only `core.pt` (~2.6 MiB) reproduces the base checkpoint predictions exactly, while loading the extension segment (~3.4 MiB total) reproduces the full expanded checkpoint predictions exactly.

## Example Commands

*(In the current CLI, segment count and order are configured via `--dna-count` and `--dna-order`.)*

```powershell
python -m genseed --dna-count 4 --dna-order variable --steps 100 --checkpoint seg4.pt
python -m genseed --init-from seg4.pt --dna-count 8 --dna-order fixed --steps 100 --checkpoint seg8.pt
```
