# Rnj-1

Essential AI Rnj-1 (`8B`) and Rnj-1.5 (`1.5-8B`).

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Verified (real weights, one GPU) |
| FSDP / HSDP | Declared, not verified |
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

Real weights, ours bf16 vs HF bf16 and fp32: PASS. Logits, ours / HF bf16: Rnj-1 0.029 / 0.035,
Rnj-1.5 0.0195 / 0.0186.

- Rnj-1, 1024 tokens.
- Rnj-1.5 instruct, 9216 tokens. transformers builds no block-local mask, so the
  HF reference was given one following vLLM's definition.

Gradients (supplementary, not a requirement): 0.78x (Rnj-1) and 1.11x
(Rnj-1.5) HF bf16's error.

The comparison script (`wave_marin/parity.py`) is not part of this repository.

No training run has been made.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/rnj1/`.
