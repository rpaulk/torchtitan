# Phi-4

Microsoft Phi-4 (`14B`) and Phi-4-mini (`mini`, partial LongRoPE).

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Verified (real weights, one GPU) |
| FSDP / HSDP | Run on a single rank only (14B recipes); multi-GPU not verified |
| Tensor (TP) | Declared, not verified |
| Sequence (SP) | Declared, not verified |
| Context (CP) | Declared, not verified; rejected (`ValueError`) past the LongRoPE original length |
| Pipeline (PP) | Not verified |

"Declared" means the shared sharding constructors set placements for it;
it has not been run.

## HF numerics check

Gate: relative L2 error against HF fp32 for logits and total gradient; it
passes when ours is at most 1.5x HF bf16's own error.

Real weights, ours vs HF bf16 and fp32, FlexAttention and varlen.

- 14B, bf16, 512 tokens: PASS. Gradient error 0.018 / 0.019 (HF bf16 0.017).
- mini, bf16, 6000 tokens: PASS. Gradient error 0.054 / 0.053 (HF bf16 0.049).
- mini, bf16, 512 tokens: varlen PASS (0.20 vs 0.54), flex FAIL (1.07 vs 0.54).
  In fp32 the same flex input matches HF (gradient error 0.0008). bf16 noise is
  the likely cause but is not proven.

The comparison script (`smol_phi_parity.py`, `flavors/parity.py`) is not part of this repository.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/phi4/`.
