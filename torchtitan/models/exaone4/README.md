# EXAONE 4

LG EXAONE 4.0 1.2B (`4.0-1.2B`) and EXAONE 4.5 33B, text decoder (`4.5-33B`) or
with its vision tower (`4.5-33B-VL`). Settings are read from the checkpoint's
`config.json`. Recipes (text only): `torchtitan_recipes/models/exaone4.py`; a
text-only export has no vision tower. The vision tower is shared with
HyperCLOVA X.

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Numerics check below |
| FSDP, TP, SP | Declared (placement checked on a fake group), not verified on GPUs |
| CP, EP, PP, HSDP | Not verified |

## HF numerics check

Released weights, one GPU, FlexAttention, 512 tokens, relative L2 of the logits
against HF fp32. A bf16 run passes when our error is at most 1.5x HF bf16's own.

| Checkpoint | ours bf16 | HF bf16 | ours fp32 |
|---|---|---|---|
| 4.0 1.2B | 0.021 | 0.023 | 4.5e-6 |
| 4.5 33B text | 0.0055 | 0.0122 | 1.8e-6 |
| 4.5 33B with image input | 0.058 | 0.056 | 0.0060 |

Not verified: training runs.

Tests (tiny random HF models): `tests/unit_tests/cpu/models/exaone4/`.
