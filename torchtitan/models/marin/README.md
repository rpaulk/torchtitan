# Marin

Stanford Marin (`8B`, Llama architecture; `32B`, Qwen3 architecture).

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Verified for 8B (real weights, one GPU) |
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

8B base and instruct, 1024 tokens, ours bf16 vs HF bf16 and fp32,
FlexAttention: PASS. Gradient error relative to HF bf16's is 1.05 (base) and
0.96 (instruct); 6 and 2 of 291 tensors exceed 1.5x.

32B has no real-weight check; only the tiny-model tests cover it.

The comparison script (`wave_marin/parity.py`) is not part of this repository.

No training run has been made.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/marin/`.
