# Main Block Options

**Language:** [한국어](../MAIN_BLOCK_OPTIONS.md) | English

These options apply to the global routed blocks, including their attention, feed-forward, and optional recurrent projections. The entropy predictor has its own independent options.

| Option | Values | Default |
| --- | --- | --- |
| `--block-quantization` | `none`, `ternary_mean`, `ternary_median` | `none` |
| `--block-recurrence` | `none`, `mlgru`, `rg_lru`, `gated_delta`, `selective_ssm` | `selective_ssm` for new CLI runs |
| `--block-activation-bits` | `0`, `4`, `8`, `16` | `0` |
| `--block-state-size` | positive integer (used by `selective_ssm`) | `4` |
| `--kv-heads` | positive divisor of query heads (GQA K/V head count) | half of query heads for new CLI runs when even |
| `--layer-loop-start` | zero-based first layer in loop body | `2` for new loop-enabled runs |
| `--layer-loop-layers` | consecutive layers whose parameters are reused | `3` |
| `--layer-loop-count` | total loop-body evaluations (`1` disables looping) | `4` for new runs with at least 8 layers |

## Attention and GQA

Context blocks use causal scaled dot-product attention (SDPA). GQA keeps the configured query head count and shares each key/value head across a group of query heads.

- Fresh CLI runs default to half as many key/value heads when the query head count is even; `--kv-heads` overrides this.
- Python `Config` defaults and older checkpoints without `kv_heads` retain the standard multi-head layout.
- The implementation passes unexpanded K/V tensors to SDPA with `enable_gqa=True` when supported, falling back to explicit repetition on older PyTorch builds.
- Actual speed and memory savings depend on the backend and device.
- The local decoder and byte decoder retain their separate attention modules.

## Layer Looping

New CLI runs with at least 8 layers repeat layers 2–4 (zero-based) four times in total.

- The loop reuses layer parameters and applies remaining-step interpolation between passes.
- Training aggregates next-byte losses from each loop prediction (arithmetic mean by default, or geometric mean via `--loop-loss-aggregation geometric`), with the final prediction taken after the remaining layers.
- Looping increases compute depending on routing.
- Looping is supported for single-segment configurations without grouped routing.

## Recurrent Memory Blocks

Existing routing and block selection remain intact. Each recurrent block processes the causal sequence of patches routed to it.

- Recurrent state is local to a single forward pass and resets for each document.
- Shared block weights also share the recurrence module.
- Generation currently recomputes the prefix on each step, so there is no persistent incremental recurrent cache.
- Recurrent implementations use sequential PyTorch loops. `gated_delta` maintains a `width × width` state, which becomes expensive at large widths.

### Paper References

| Axis | Option | Reference Principle |
| --- | --- | --- |
| Weight quantization | `ternary_mean` | [BitNet b1.58](https://arxiv.org/abs/2402.17764) — mean absolute value ternary scaling |
| Weight quantization | `ternary_median` | [BitNet b1.58 Reloaded](https://arxiv.org/abs/2407.09527) — median absolute value variant |
| Recurrence | `mlgru` | [minGRU](https://arxiv.org/abs/2410.01201) — minimal gated linear recurrence |
| Recurrence | `rg_lru` | [Griffin](https://arxiv.org/abs/2402.19427) — input-dependent decay recurrence |
| Recurrence | `gated_delta` | [Gated Delta Networks](https://arxiv.org/abs/2412.06464) — gated delta-rule state update |
| Recurrence | `selective_ssm` | [Mamba](https://arxiv.org/abs/2312.00752) — input-dependent selective state space update |

These are reference implementations adapting core update rules to routed patch blocks rather than full reproductions of the original models.

## Fake Quantization

Ternary weights (`ternary_mean`, `ternary_median`) and activation precision (`4`, `8`, `16`) use fake quantization with a straight-through estimator (STE).

- Parameters remain stored in floating point; packed storage and custom low-bit kernels are not included.
- These reference paths do not guarantee inference speedups or memory savings.

## Usage and Checkpoint Compatibility

```powershell
python -m genseed --block-quantization ternary_mean --block-recurrence mlgru --steps 100 --checkpoint run.pt
```

- Selected flags are saved in the checkpoint configuration and reused during generation.
- `--resume` and `--init-from` reject explicitly passed flags that conflict with the saved checkpoint configuration. Start a new model to change block options.
- Python `Config` defaults `block_recurrence` to `none`, and older checkpoints load with their original saved settings.
