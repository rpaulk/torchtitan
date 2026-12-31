# Granite

IBM Granite 4.2 (`4.2-3B`, `4.2-8B`, `4.2-30B`).

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Verified (real weights, one GPU) |
| FSDP / HSDP | Run on a single rank only (3B recipes); multi-GPU not verified |
| Tensor (TP) | Declared, not verified |
| Sequence (SP) | Declared, not verified |
| Context (CP) | Declared, not verified |
| Pipeline (PP) | Not verified |

"Declared" means the shared sharding constructors set placements for it;
it has not been run.

## HF numerics check

Gate: relative L2 error against HF fp32 for logits and total gradient; it
passes when ours is at most 1.5x HF bf16's own error.

Real weights, ours bf16 vs HF bf16 and fp32, FlexAttention and varlen.

- 3B, 1024 tokens: PASS in aggregate. Logit and gradient errors are below HF bf16's
  (ratios 0.83/0.86 and 0.62/0.54); 2 to 3 of 363 tensors exceed 1.5x.
- 8B and 30B, 512 tokens: PASS. Gradient error ours/HF bf16 is 0.38/0.40 (8B flex),
  0.32/0.40 (8B varlen), 0.53/0.44 (30B flex), 0.44/0.44 (30B varlen).

The comparison script (`granite_parity.py`) is not part of this repository.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/granite/`.
