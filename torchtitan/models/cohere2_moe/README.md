# Cohere2 MoE

Command A+ text model (`218B`, MoE). Vision is not ported.

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Not verified (see the layer-split run below) |
| FSDP / HSDP | Declared, not verified |
| Tensor (TP) | Declared, not verified |
| Sequence (SP) | Declared, not verified |
| Context (CP) | Declared, not verified |
| Pipeline (PP) | Not verified |
| Expert (EP) | Declared, not verified |

"Declared" means the shared sharding constructors set placements for it;
it has not been run.

## HF numerics check

Compared: logits of the same checkpoint and input against HF in fp32 and bf16,
as relative L2 error. A bf16 run passes when our error against HF fp32 is at
most 1.5x HF bf16's own.

CohereLabs/command-a-plus-05-2026-bf16, one process with the layers split over
8 GPUs (not a torchtitan parallelism), 4608 tokens, FlexAttention: PASS. In bf16
our logit error is 0.99x HF bf16's.

| Run | Logit error | Gradients (supplementary, not a requirement) |
|---|---|---|
| ours bf16 vs HF fp32 | 0.030 | 0.169 |
| HF bf16 vs HF fp32 | 0.031 | 0.126 |
| ours fp32 vs HF fp32 | 0.0022 | 0.00076 |

The comparison script (`parity.py`) is not part of this repository.

No training run has been made.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/cohere2_moe/`.
