# HyperCLOVA X SEED Think

`14B`, and `32B` as the text decoder or with its vision tower (`32B-VL`).
Settings are read from the checkpoint's `config.json`. The decoder reuses
Granite's scaled attention and embedding; the vision tower is EXAONE 4.5's.
Recipes (text only): `torchtitan_recipes/models/hyperclovax.py`; a text-only
export has no vision tower.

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
| 14B | 0.012 | 0.012 | 5.3e-6 |
| 32B text | 0.035 | 0.036 | 1.0e-5 |
| 32B with image input | 0.159 | 0.151 | 0.066 |

Open: with image input, fp32 does not match HF closely (logits 0.066, gradients
0.83 relative L2), while text-only fp32 does. The cause is not known.

Not verified: training runs.

Tests (tiny random HF models): `tests/unit_tests/cpu/models/hyperclovax/`, and
the vision tower in `tests/unit_tests/cpu/models/exaone4/test_exaone4_vision.py`.
