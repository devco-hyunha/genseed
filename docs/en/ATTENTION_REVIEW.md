# Attention Alternatives & Numerical Diagnostics Review

**Language:** [한국어](../ATTENTION_REVIEW.md) | English

A technical review of global and decoder attention mechanisms in GenSeed, evaluating candidate alternatives across causality, expressivity, compute/memory cost, and implementation risk.

## Summary of Decisions

1. **Retain SDPA-based causal self-attention in global blocks.** New CLI models default to GQA using native PyTorch SDPA `enable_gqa=True` where supported, with an explicit K/V repetition fallback for older PyTorch versions.
2. **Do not replace global attention with linear attention, SSM, RG-LRU, or minGRU.** Keep them under `--block-recurrence` as auxiliary patch-level recurrent memory for controlled long-context comparisons.
3. **Keep decoder local self-attention opt-in (disabled by default).** In the 64-byte window experiment, a `0.0009 bits/byte` gain came at ~48% higher CPU runtime.
4. **Standardize log units and recurrent retention diagnostics.** Report entropy and BPB strictly in bits ($\log_2$), and measure recurrent gate retention $a$ via e-fold horizon ($-1/\ln a$) and cumulative log-retention ($\exp(\sum \ln a_j)$).

## Candidate Comparison

| Candidate | Causality | Time | State / KV Memory | QKV Params | Decision |
| --- | --- | --- | --- | --- | --- |
| **SDPA Causal MHA** | Strict | $O(T^2 d)$ | $O(T^2)$ (fused in SDPA) | $3d^2 + d^2$ | Core baseline |
| **GQA ($g < h$)** | Strict | $O(T^2 d)$ | $g/h \times$ KV | $d^2(1 + 2g/h) + d^2$ | New CLI default (`g = h/2`) |
| **Sliding-window / Hybrid** | Strict | $O(TWd)$ | $O(TW)$ | Similar | Opt-in only (disabled by default) |
| **Linear Attention / `gated_delta`** | Strict | $O(Td^2)$ | $O(d^2)$ | Similar | Not for global replacement; keep as recurrence |
| **Selective SSM (`selective_ssm`)** | Strict | $O(Tdn)$ | $O(dn)$ | Separate | Keep as recurrence option |
| **RG-LRU / minGRU** | Strict | $O(Td)$ | $O(d)$ | Separate | Keep as low-cost recurrent baselines |
| **Conv / Token Mixing** | Needs design | $O(T)$–$O(T\log T)$ | Low | Separate | Deferred |

## Key Technical Notes

### 1. SDPA and GQA

- Explicit `qkv` projection + `F.scaled_dot_product_attention(..., is_causal=True)` unifies the standard and quantized attention paths and avoids boolean mask convention mismatches from `nn.MultiheadAttention`.
- GQA reduces QKV projection parameters and future KV-cache memory, though generation currently recomputes prefixes per byte so inference cache savings are not yet realized.
- At small widths (`width=32/64`), savings are modest, so GQA configurations should be benchmarked against full MHA (`g = h`) baselines.
- Activation-informed asymmetric head grouping (AsymGQA) is treated as a potential offline conversion tool for existing MHA checkpoints rather than a from-scratch training rule.

### 2. Local / Sliding-Window Attention

- The byte decoder relies on **causal cross-attention over completed patch summaries**, which should not be replaced by local self-attention.
- Applying sliding windows to global blocks risks losing document-level patch retrieval and is reserved for dedicated long-context hybrid experiments.

### 3. Linear Attention & Recurrent Memory

- `gated_delta` uses a `width × width` state matrix, making sequential Python loops costly at larger widths.
- `selective_ssm`, `rg_lru`, and `mlgru` reset state per document and are evaluated not only by retention statistics but also by BPB sensitivity under past-context perturbation or recurrence ablation.

## Numerical & Quantization Diagnostics

- **Entropy / BPB units**: Convert nat-based outputs (such as `torch.special.entr`) by multiplying by $\log_2 e$ to keep all entropy and BPB metrics in bits.
- **Recurrent retention**: Compute cumulative retention $R = \prod a_j = \exp(\sum \ln a_j)$ and interval e-fold horizon $-n / \sum \ln a_j$ in log space to avoid underflow.
- **Quantization output error**: Alongside weight-space relative MSE, measure input-dependent output error during evaluation diagnostics:

$$E_{\text{output}} = \frac{\|(W - Q)X\|_F^2}{\|WX\|_F^2 + \epsilon}$$

## References

- [Optimised Grouped-Query Attention Mechanism for Transformers](https://openreview.net/forum?id=13MMghY6Kh)
- [Cost-Optimal Grouped-Query Attention for Long-Context Modeling](https://aclanthology.org/2025.emnlp-main.272/)
- [PyTorch SDPA Documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
