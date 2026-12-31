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

Compared: logits of the same checkpoint and input against HF in fp32 and bf16,
as relative L2 error. A bf16 run passes when our error against HF fp32 is at
most 1.5x HF bf16's own.

Real weights, ours bf16 vs HF bf16 and fp32, FlexAttention and varlen.

- 3B, 1024 tokens: PASS. Logit error is 0.83x / 0.86x HF bf16's.
- 8B and 30B, 512 tokens: PASS. Logits, ours / HF bf16: 8B flex 0.034 / 0.040,
  8B varlen 0.034 / 0.040, 30B flex 0.027 / 0.030, 30B varlen 0.031 / 0.030.

Gradients (supplementary, not a requirement), error relative to HF bf16's or ours / HF bf16:
3B 0.62x / 0.54x, 8B flex 0.38 / 0.40, 8B varlen 0.32 / 0.40, 30B flex
0.53 / 0.44, 30B varlen 0.44 / 0.44.

The comparison script (`granite_parity.py`) is not part of this repository.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/llama3/test_granite.py`.
