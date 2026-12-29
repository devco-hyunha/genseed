# GenSeed (Python)

**Language:** [한국어](README.md) | English

A PyTorch-based experimental byte-level (UTF-8) language model project. It implements dynamic patching (inspired by Byte Latent Transformer), conditional block routing, learnable N-gram hash embeddings and ephemeral candidate dictionaries, modular segment-chain expansion, and weight-budget-aware selective loading for inference—backed by controlled quantitative experiments.

## Key Features

- **Byte Encoder → Patch-Level Global Blocks → Byte Decoder**: Operates directly on UTF-8 bytes without a subword tokenizer, enforcing strict causality across patch boundaries and decoder cross-attention.
- **Dynamic Patching**: Supports fixed-length (`fixed`), empirical-entropy (`entropy`), and predictor-driven predictive entropy (`predicted`) patching with optional UTF-8 scalar boundary alignment.
- **Conditional Routing & Memory Modules**: Activates optional blocks based on patch representations and per-block quotas (`--router-quota`), and supports toggling/comparing learnable 3–8-byte hash embeddings and request-scoped ephemeral candidate dictionaries.
- **Configurable Main Blocks**: Supports SDPA causal self-attention with GQA (`--kv-heads`), parameter-shared layer looping (`--layer-loop-*`), fake ternary quantization (`ternary_mean`, `ternary_median`), and patch-level recurrent memory (`selective_ssm`, `rg_lru`, `mlgru`, `gated_delta`).
- **Segment Chain Expansion & Selective Loading**: Expands models by freezing base weights and initializing new segment residual gates at zero to preserve prior predictions. Exported inference bundles allow loading only the base weights (`core.pt`) or selectively adding extension segments within a MiB weight budget.

## Installation & Quick Start

Requirements: Python 3.10+, PyTorch 2.4+, NumPy 1.24+

```powershell
python -m pip install -e ".[test]"
python -m pytest -q
```

Run the built-in small synthetic benchmark to verify wiring, causality, and routing/memory ablations:

```powershell
python -m genseed --steps 100 --patching entropy --memory both --compare
```

The CLI outputs JSON metrics including loss, bits per byte (BPB), block utilization, ephemeral dictionary stats, and generation samples. `--compare` evaluates static path, routing-only, hash-only, dictionary-only, and combined memory under identical seeds and data.

## Training on a Custom Corpus

Pass a directory containing `train.jsonl`, `validation.jsonl`, and `test.jsonl` via `--data`:

- General language modeling: `{"text": "document body", "source": "source_id"}`
- Question answering (loss computed on completion bytes only): `{"prompt": "Q: ...\nA: ", "completion": "answer", "source": "qa"}`

Duplicate documents or prompts across splits are rejected automatically.

```powershell
python -m genseed --data ./corpus --limit 2048 --steps 5000 --memory both --patching entropy --validation-every 500 --checkpoint-every 500 --checkpoint run.pt
```

### Checkpointing, Resuming, and Fine-Tuning

```powershell
# Save and resume on the same corpus
python -m genseed --steps 25 --checkpoint run.pt
python -m genseed --resume --steps 25 --checkpoint run.pt
python -m genseed --rollback --steps 0 --checkpoint run.pt

# Initialize from an existing checkpoint on a new corpus/task
python -m genseed --init-from run.pt --data ./qa --limit 2048 --lr 0.0003 --steps 1000 --checkpoint qa.pt
```

- `--resume` restores model weights, optimizer state, corpus cursor, RNG state, and sequence layout.
- `--init-from` loads model configuration and weights only, starting fresh with a new optimizer and corpus cursor.

### Notable Training Options

- **Model architecture**: `--width`, `--heads`, `--kv-heads`, `--layers`, `--patch-size`, `--entropy-threshold`, `--patch-positions`, `--decoder-window 64`, `--hash-buckets`
- **Training control**: `--batch-size`, `--train-window prefix|rotate`, `--loop-loss-aggregation arithmetic|geometric`, `--skip-test`
- **Optimizer**: AdamW by default, or `--lr 0.003 --ranger` (PyTorch RAdam + Lookahead + gradient-alignment learning-rate adaptation, with `--ranger-min-lr` floor)

## Segment Chain Expansion & Bundled Inference

Configure segment count and execution order with the current CLI flags `--dna-count 1|2|4|8` and `--dna-order fixed|variable`. All segments share the byte encoder and decoder.

```powershell
python -m genseed --dna-count 2 --dna-order variable --steps 100 --checkpoint seg2.pt
python -m genseed --init-from seg2.pt --dna-count 4 --dna-order fixed --steps 100 --checkpoint seg4.pt
```

When expanding via `--init-from`, existing segments and shared weights are frozen, and new segment output gates start at zero so predictions immediately after expansion remain identical to the base model.

Export an expanded checkpoint into a modular inference bundle (`core.pt` + separate extension segment files):

```powershell
python -m genseed.bundle grown.pt ./local-model
python -m genseed.generate ./local-model --prompt "Once upon a time "
python -m genseed.generate ./local-model --dna-count 2 --prompt "Once upon a time "
python -m genseed.generate ./local-model --weight-budget-mib 3.5 --prompt "Once upon a time "
```

Direct generation from a single checkpoint is also supported (UTF-8-valid greedy decoding by default, plus `--temperature`, `--top-k`, `--seed`, and `--raw-bytes`):

```powershell
python -m genseed.generate run.pt --prompt "Once upon a time " --bytes 48 --temperature 0.8 --top-k 20 --seed 7
```

## Documentation

- [Architecture Overview](docs/en/ARCHITECTURE.md): Data flow, patching, routing, memory modules, and selective bundle loading
- [Main Block Options](docs/en/MAIN_BLOCK_OPTIONS.md): Reference for GQA, layer looping, fake quantization, and recurrent blocks
- [Predictive Entropy Patching](docs/en/PREDICTIVE_PATCH_OPTIONS.md): Global/relative entropy rules, predictor architectures, and UTF-8 boundary alignment
- [Attention Alternatives Review](docs/en/ATTENTION_REVIEW.md): Technical comparison of SDPA, GQA, sliding-window, linear attention, and SSM/RG-LRU
- [Korean Corpus Experiments](docs/en/EXPERIMENTS.md): Quantitative results on learning rate, model width, decoder local attention, and continued training
- [Segment Chain Comparison](docs/en/SEGMENT_CHAIN_COMPARISON.md): 1/2/4/8-segment chain benchmarks and prediction-preserving 1→2 expansion

## License

This project is licensed under the **MIT + No Capture License (MITNC-1.1)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`, Source-Available). See [LICENSE](LICENSE) for full terms.
