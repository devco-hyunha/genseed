# GenSeed Architecture Overview

**Language:** [한국어](../ARCHITECTURE.md) | English

GenSeed is an experimental PyTorch language model that operates directly on UTF-8 bytes, dynamically groups bytes into patches, conditionally routes patch-level global blocks, and decodes next-byte predictions.

## 1. End-to-End Execution Flow

```text
UTF-8 Byte Input
  │
  ├─► [Hash N-gram Embeddings (3–8 bytes, optional)] ──┐
  │                                                    ▼
  ├─► [Byte Encoder] ──► [Causal Patching (fixed / entropy / predicted)]
  │                            │
  │                            ▼
  │                 [Global Patch Block Stack / Segment Chain]
  │                 - SDPA Causal Attention (with GQA)
  │                 - Optional parameter-shared layer looping
  │                 - Conditional router & per-block quotas
  │                 - Optional patch-level recurrence (SSM / RG-LRU / minGRU / Gated Delta)
  │                 - Optional request-scoped ephemeral dictionary
  │                            │
  │                            ▼
  └─► [Byte Decoder] ◄── (Causal cross-attention over completed patch summaries)
            │
            ▼
      Next-Byte Logits (+ optional ephemeral dictionary advice)
```

Every component enforces **strict causality**. Patch boundary decisions, routing choices, hash lookups, and decoder cross-attention at position `t` depend only on bytes observed up to `t` and patches that have already completed.

## 2. Patching

- **`fixed`**: Groups bytes into fixed-length chunks (`--patch-size`).
- **`entropy`**: Splits patches based on empirical entropy of bytes observed within the current patch.
- **`predicted`**: Uses an auxiliary predictor (a 2-byte probability table or a separately trained, frozen neural predictor) to compute next-byte predictive entropy $H = -\sum p(v)\log_2 p(v)$ and split using either a `global` threshold or a `relative` increase threshold.
- **`--patch-boundary unicode`**: Delays patch boundaries until the current UTF-8 scalar value finishes so multibyte characters are not split mid-codepoint.

See [Predictive Entropy Patching](PREDICTIVE_PATCH_OPTIONS.md) for full details and paper references.

## 3. Sequence Assembly & Conditional Routing

Global layer layouts are assembled from a declarative sequence specification:

- **Required blocks** execute for every patch.
- **Optional blocks** are selected by a router from the current patch representation within allowed paths and activation budgets.
- **`--router-quota`**: Enforces per-block patch quotas when multiple alternative blocks are available in a stage, preventing collapse onto a single block. Quotas reset per document and never inspect future patch scores.

## 4. Memory Modules

Two memory mechanisms can be enabled independently or combined:

| Mechanism | Lifetime | Behavior |
| --- | --- | --- |
| **Fixed Hash N-gram Tables** | Persisted with model weights | Hashes 3–8-byte suffixes ending at each byte position and adds learnable embeddings to encoder inputs |
| **Ephemeral Candidate Dictionary** | Request × active block | Builds and re-scores candidate continuations from observed bytes while a block is active, adds advice to decoder logits, and reclaims state on deactivation or request end |

Hash tables in an existing checkpoint can be expanded by an integer multiple via `--hash-buckets`, cloning existing embeddings and Adam states to preserve initial predictions.

## 5. Main Blocks & Decoder

- **Global context blocks**: Use PyTorch SDPA causal self-attention. Fresh CLI runs default to GQA with half as many key/value heads as query heads when the query head count is even.
- **Layer looping**: Fresh CLI runs with at least 8 layers can reuse parameters across consecutive middle layers (default layers 2–4) for multiple passes, combining per-pass losses via arithmetic or geometric mean (`--loop-loss-aggregation`).
- **Recurrence & fake quantization**: Optional patch-level recurrent modules (`selective_ssm`, `rg_lru`, `mlgru`, `gated_delta`) and STE fake ternary quantization (`ternary_mean`, `ternary_median`). See [Main Block Options](MAIN_BLOCK_OPTIONS.md).
- **Byte decoder**: Performs causal cross-attention over completed patch summaries, with optional local causal self-attention over the recent `W` bytes (`--decoder-window`).

## 6. Segment Chain Expansion & Bundled Inference

- **Chain layout**: Connects multiple 6-block segments in either a `fixed` order or a `variable` cyclic order determined by the completed patch byte sum modulo segment count. All segments share the byte encoder and decoder.
- **Prediction-preserving expansion**: Increasing segment count via `--init-from` freezes existing segments and shared weights while initializing new segment residual connection gates at zero, preserving exact baseline predictions at step 0.
- **Selective loading (`genseed.bundle`)**: Splits an expanded checkpoint into `core.pt` and separate extension segment files. During inference (`genseed.generate`), default execution loads only `core.pt`, while the CLI `--dna-count` or `--weight-budget-mib` flags selectively load extension segments within a memory budget.

## 7. Package Structure

```text
genseed/
├── __main__.py, bundle.py, generate.py, sweep.py   # CLI entrypoints
├── cli_config.py, cli_data.py, config_validation.py, device.py
├── model/       # BLT, block options, routing, segments, memory, quantization, sequence
├── patching/    # Dynamic & predictive entropy patching and entropy predictors
├── train/       # Training loop, Ranger/Muon optimizers, schedules, objectives
├── data/        # Corpus loading, deduplication, curriculum, sentence chunking
├── inference/   # Checkpointing, UTF-8-constrained decoding, checkpoint upgrades
└── eval/        # Evaluation, diagnostics, gradient diagnostics, Korean eval suite
```

## 8. Current Limitations

- Generation currently recomputes the prefix on each byte step; there is no persistent incremental KV or recurrent state cache yet.
- Quantization and 2:4 sparsity are floating-point PyTorch reference simulations without packed storage or custom low-precision kernels.
- Recurrent blocks execute via sequential PyTorch loops and are not optimized for high-throughput large-width execution.
