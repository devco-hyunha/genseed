# Predictive Entropy Patching Options

**Language:** [한국어](../PREDICTIVE_PATCH_OPTIONS.md) | English

## Scope

Patch boundary policies and next-byte probability predictors can be configured independently. A predictor observes only bytes up to position `t` and outputs the next-byte distribution. Predictive entropy is defined in bits:

$$H = -\sum p(v) \log_2 p(v)$$

The entropy $H$ computed at index `t` estimates uncertainty for the byte following `t`; when the boundary rule triggers, the current patch closes at `t`.

- Empirical byte-frequency patching is `entropy`, while the default `predicted` predictor is a 2-byte context probability table (`table`).
- Neural predictors are trained separately and frozen before being used for patch segmentation.
- Each predictor option adapts principles from the cited papers as a reference implementation and does not reproduce full paper scale or custom kernels.

## Paper Mapping & Limitations

| Reference | Principle Adapted | Options & Limitations |
| --- | --- | --- |
| [BLT](https://arxiv.org/html/2412.09871) | Small autoregressive byte LM next-byte entropy, global and relative rise thresholds | `transformer` predictor, `global` and `relative` rules; does not replicate original predictor scale |
| [MatMul-free LM](https://arxiv.org/html/2406.02528) | Ternary weights with linearized gated recurrence | `mlgru` predictor + ternary quantization; floating-point reference ops without matmul-free kernels |
| [BitNet b1.58](https://arxiv.org/html/2402.17764) | Mean-abs ternary weights and activation quantization | `ternary_mean` and activation bits via STE fake quantization |
| [BitNet Reloaded](https://arxiv.org/html/2407.09527) | Mean vs. median scaling and low-bit activations in small models | `ternary_median`, 4/8/16-bit symmetric per-input activation quantization |
| [When are 1.58 bits enough?](https://arxiv.org/abs/2411.05882) | Task/model sensitivity and kernel dependence of quantization | Supports controlled comparison against `none` baseline |
| [Gated Delta Networks](https://arxiv.org/html/2412.06464) | Decay combined with error-driven delta updates | Single-head `gated_delta` reference predictor (no fused chunk kernel) |
| [Griffin](https://arxiv.org/html/2402.19427) | Input/recurrent gates with stable RG-LRU updates | `rg_lru` recurrent predictor (not full hybrid architecture) |
| [Mamba](https://arxiv.org/html/2312.00752) | Input-dependent selective state space model | Diagonal `selective_ssm` reference implementation (no fused selective scan) |

## Options

- **`--patching`**: `entropy`, `fixed`, or `predicted`. The options below apply when `predicted` is selected.
- **`--predictive-rule`**:
  - `global`: closes a patch when $H \ge \text{predictive-threshold}$.
  - `relative`: closes a patch when the increase over the previous $H$ meets or exceeds `relative-threshold`.
- **`--patch-size` / `--min-patch-size`**: Maximum and minimum patch lengths in bytes.
- **`--patch-boundary unicode`**: Defers patch boundaries until the current UTF-8 scalar value completes (may exceed `patch-size` by up to 3 bytes; invalid UTF-8 raises an error). Does not guarantee grapheme cluster or word boundaries.
- **`--entropy-model`**: `table`, `transformer`, `mlgru`, `rg_lru`, `gated_delta`, or `selective_ssm`. Neural models operate over a sliding context window and remain frozen during main-model training.
- **`--predictor-quantization` / `--predictor-activation-bits` / `--predictor-sparsity`**:
  - Quantization: `none`, `ternary_mean`, `ternary_median`, `int8`
  - Activation bits: `0`, `4`, `8`, `16`
  - Sparsity: `none`, `2:4` (retains the top 2 by magnitude in every group of 4 linear weights)
  - All are floating-point PyTorch simulations without guaranteed compression or speedup.
- **`--calibrate-patch-bytes` / `--calibration-documents`**: Automatically calibrates the entropy threshold on a training sample to match a target mean patch length.

## Evaluation Protocol & Notes

- Validation splits are strictly excluded from predictor training.
- Predictor checkpoints with a mismatched training corpus fingerprint are rejected at load time.
- Compare conditions under identical seeds and document order, reporting validation/test BPB, mean bytes/patch, throughput, peak memory, generation consistency, and separate predictor training cost.
- Sliding-window recomputation in the reference implementation can be slow, especially for recurrent predictors.
