# Mistral 4

Mistral Small 4 text model (`small4_119b`, MoE). Vision is not ported.

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Covered by a GPU test on a tiny model |
| FSDP / HSDP | Verified (FSDP, real weights, 8 GPUs); HSDP not verified |
| Tensor (TP) | Rejected (`ValueError`) |
| Context (CP) | Rejected (`ValueError`) |
| Expert (EP) | Rejected (`ValueError`) |
| Sequence (SP) | Not verified |
| Pipeline (PP) | Not verified |

## HF numerics check

Compared: logits of the same checkpoint and input against HF in fp32 and bf16,
as relative L2 error. A bf16 run passes when our error against HF fp32 is at
most 1.5x HF bf16's own.

Mistral-Small-4-119B under 8-GPU FSDP, 512 tokens, FlexAttention, bf16 and fp32
vs HF bf16 and fp32: PASS.

| Run | Logit error | Gradients (supplementary, not a requirement) |
|---|---|---|
| ours bf16 vs HF fp32 | 0.135 | 0.637 |
| HF bf16 vs HF fp32 | 0.136 | 0.914 |
| ours fp32 vs HF fp32 | 4e-6 | 9e-5 |

Not verified: positions above 8192, SDPA on real weights, the trainer's default
precision.

The comparison script (`mistral4/compare.py`) is not part of this repository.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/mistral4/`, `tests/unit_tests/gpu/models/mistral4/`.
