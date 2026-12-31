# Apertus

Swiss AI Apertus (`8B`) and the Apertus 1.5 text path (`1.5-8B`, `1.5-70B`).

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Verified (real weights, one GPU) |
| FSDP / HSDP | Verified (8B pretrain, CPT, SFT and LoRA recipe smoke runs, 2 GPUs) |
| Tensor (TP) | Rejected (`ValueError`): no TP sharding for xIELU |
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

| Model | Tokens | Logits (flex / varlen / HF bf16) | Gradients (supplementary, not a requirement) (flex / varlen / HF bf16) |
|---|---|---|---|
| 8B | 512 | 0.031 / 0.032 / 0.038 | 0.90 / 0.98 / 1.08 |
| 1.5-8B | 512 | 0.023 / 0.023 / 0.025 | 0.18 / 0.19 / 0.40 |
| 1.5-70B (4-GPU layer split) | 1024 | 0.034 / 0.034 / 0.037 | 0.21 / 0.17 / 0.26 |

All PASS. The image and audio parts of 1.5 are not ported.

The comparison script (`apertus_parity.py` and per-flavor variants) is not part of this repository.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/apertus/`.
