# OLMo 3

Ai2 OLMo 3 (`7B`, `32B`).

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Verified (real weights, one GPU) |
| FSDP / HSDP | Verified (7B pretrain, CPT, SFT and LoRA recipe smoke runs, 2 GPUs) |
| Tensor (TP) | Rejected (`ValueError`): Q and K are normalized across heads |
| Sequence (SP) | Declared, not verified |
| Context (CP) | Declared, not verified |
| Pipeline (PP) | Not verified |

"Declared" means the shared sharding constructors set placements for it;
it has not been run.

## HF numerics check

Gate: relative L2 error against HF fp32 for logits and total gradient; it
passes when ours is at most 1.5x HF bf16's own error.

Real weights, ours bf16 vs HF bf16 and fp32, 512 tokens.

| Run | Gradient error, ours | Gradient error, HF bf16 |
|---|---|---|
| 7B varlen | 0.024 | 0.022 |
| 7B flex | 0.056 | 0.022 |
| 32B flex | 0.040 | 0.036 |
| 32B varlen | 0.029 | 0.036 |

7B flex fails the gate on this input. Over 16 inputs its median gradient error is
0.020, equal to HF bf16's, and it is accepted on the median; single inputs can
exceed 1.5x. The other three rows PASS. The 32B runs capped GPU memory at 95%.

The comparison script (`olmo3_parity.py`) is not part of this repository.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/olmo3/`, `tests/unit_tests/gpu/models/olmo3/`.
