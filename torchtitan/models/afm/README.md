# AFM

Arcee AFM (`4.5B`). Settings are read from the checkpoint's `config.json`.

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Verified (real weights, one GPU) |
| FSDP / HSDP | Not verified on GPUs (placement checked on a 4-rank fake group) |
| Tensor (TP) | Declared, not verified |
| Sequence (SP) | Declared, not verified |
| Context (CP) | Declared, not verified |
| Pipeline (PP) | Not verified |

"Declared" means the shared sharding constructors set placements for it;
it has not been run.

## HF numerics check

Gate: relative L2 error against HF fp32 for logits and total gradient; it
passes when ours is at most 1.5x HF bf16's own error.

AFM-4.5B-Base, ours bf16 and fp32 vs HF bf16 and fp32, 512 and 6144 tokens,
FlexAttention and varlen: PASS in bf16.

| Run | Grad error, ours bf16 | Grad error, HF bf16 |
|---|---|---|
| flex, 512 | 0.130 | 0.165 |
| flex, 6144 | 0.359 | 0.321 |
| varlen, 512 | 0.142 | 0.165 |
| varlen, 6144 | 0.325 | 0.396 |

fp32 FlexAttention, 512 tokens: ours matches HF (logits 4e-6, gradients 2e-5).

The comparison script (`afm_parity.py`) is not part of this repository.

No training run has been made.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/afm/`.
