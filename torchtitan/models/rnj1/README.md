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

Gate: relative L2 error against HF fp32 for logits and total gradient; it
passes when ours is at most 1.5x HF bf16's own error.

Real weights, ours bf16 vs HF bf16 and fp32: PASS.

- Rnj-1, 1024 tokens: gradient error 0.78x HF bf16's; 7 of 418 tensors exceed 1.5x.
- Rnj-1.5 instruct, 9216 tokens: gradient error 1.11x HF bf16's; 24 of 418 tensors
  exceed 1.5x. transformers builds no block-local mask, so the HF reference was
  given one following vLLM's definition.

The comparison script (`wave_marin/parity.py`) is not part of this repository.

No training run has been made.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/rnj1/`.
