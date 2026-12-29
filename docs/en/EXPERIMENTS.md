# Korean Corpus Experiments

**Language:** [한국어](../EXPERIMENTS.md) | English

Controlled quantitative benchmarks on a Korean corpus mixing educational documents (quality score 3–4) and kowikitext at an 80:20 document ratio. The default split contains 5,000 training documents and 40 documents each for validation and test, deduplicated across splits by the first 65 bytes. All figures reflect measurements for this corpus and seed.

## 1. Batch-8 Continued Training & Learning Rate Ablation

Starting from a 4-layer, 2,048-byte context, 5,000-step checkpoint, each condition ran for 1,000 additional steps over the exact same 8,000 documents (6,397 educational + 1,603 kowikitext; 16,384,000 predicted bytes).

The shared starting validation loss was `2.534944 bits/byte`. To isolate Ranger's adaptive learning-rate behavior (initial `0.003`), fixed `0.0003` and fixed `0.003` baselines were evaluated alongside it.

| Additional Steps | Fixed `0.0003` | Ranger (init `0.003`) | Fixed `0.003` |
| ---: | ---: | ---: | ---: |
| 0 | 2.534944 | 2.534944 | 2.534944 |
| 240 | 2.490413 | 2.474415 | 2.474415 |
| 400 | 2.485363 | 2.464304 | 2.464016 |
| 800 | 2.477123 | 2.452873 | 2.451865 |
| 1,000 | 2.474347 | 2.447894 | 2.446896 |

The final gap between Ranger and fixed `0.003` was roughly `0.001 bits/byte`, indicating that most of the improvement at batch size 8 came from the higher learning rate rather than adaptive scheduling alone.

## 2. Architecture & Training Ablations

### Patch Positions & Rotating Document Windows

400 additional steps from the same 5,000-step checkpoint at batch size 1 and fixed learning rate `0.0003` (validation `bits/byte`):

| Configuration | Document Prefix | Document Body |
| --- | ---: | ---: |
| Baseline | 2.48721 | 2.46181 |
| Patch positions (`--patch-positions`) | 2.48722 | 2.46181 |
| Rotating window (`--train-window rotate`) | 2.49067 | 2.46134 |

Adding patch position embeddings showed negligible difference over short fine-tuning, while rotating windows slightly improved body BPB at a small cost to prefix BPB.

### Model Width (`width=32` vs `width=64`)

Trained from scratch with 4 layers, batch size 1, 512 bytes/doc, learning rate `0.003`, and 1,024 hash buckets:

**At 1,000 steps (`bits/byte`)**

| Global Width | Parameters | 512B Val | 512B Test | 2,048B Val | 2,048B Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 | 254,981 | 3.04628 | 2.92094 | 2.99769 | 2.88980 |
| 64 | 589,573 | 2.84836 | 2.71944 | 2.81046 | 2.70477 |

**At 5,000 steps (+4,000 steps, `bits/byte`)**

| Global Width | 512B Val | 512B Test | 2,048B Val | 2,048B Test |
| --- | ---: | ---: | ---: | ---: |
| 32 | 2.55232 | 2.44206 | 2.52708 | 2.42811 |
| 64 | 2.39506 | 2.30234 | 2.38572 | 2.29770 |

At 5,000 steps, `width=64` achieved 6.2% lower 512B validation BPB, and mean character 3-gram repetition across 5 UTF-8-constrained greedy prompts dropped from `35.6%` (`width=32`) to `16.7%` (`width=64`). At this scale, factual question completion remained unreliable.

### Decoder Local Self-Attention (`--decoder-window 64`)

Continued for 400 steps from the `width=64`, 4-layer 5,000-step checkpoint at 2,048 bytes/doc, batch size 1, fixed `0.0003`. The new local attention output projection was zero-initialized to preserve exact initial predictions.

| Decoder | Start Val | Final Val | Final Test | CPU Time |
| --- | ---: | ---: | ---: | ---: |
| Baseline decoder | 2.385719 | 2.352653 | 2.263814 | 45.4s |
| Local attention (64B) | 2.385719 | 2.351801 | 2.262986 | 67.2s |

Short adaptation yielded only `~0.0009 bits/byte` improvement while increasing CPU time by ~48%, and greedy outputs on the 5 test prompts were byte-identical. Training with local attention from scratch remains a separate evaluation target.

### Continued Training on 5,000 New Documents

Resuming weights and AdamW state from the `width=64`, 4-layer, 2,048-byte, 5,400-step checkpoint, training continued for 5,000 steps on 5,000 non-overlapping documents (4,000 educational + 1,000 kowikitext; 10.24M predicted bytes) at batch size 1 and fixed `0.0003`:

| Additional Steps | Val bits/byte | Test bits/byte |
| ---: | ---: | ---: |
| 0 | 2.35265 | 2.26381 |
| 1,000 | 2.33163 | — |
| 2,000 | 2.31832 | — |
| 3,000 | 2.30433 | — |
| 4,000 | 2.29198 | — |
| 5,000 | 2.28345 | 2.19655 |

Test next-byte accuracy improved from `52.01%` to `53.20%` in ~489.5s on CPU, though factual QA and open-ended generation quality remained limited at this parameter scale.

## 3. Generation & QA Path Verification

- **UTF-8-constrained decoding**: Raw byte-greedy generation frequently produced truncated UTF-8 endings, whereas UTF-8-constrained decoding eliminated invalid byte sequences across all samples.
- **QA loss masking**: Prompt-conditioned completion-only loss, checkpointing, and resume paths were verified on small-scale QA datasets; large-scale QA response quality remains future work.
