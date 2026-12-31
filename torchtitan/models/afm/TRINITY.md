# Arcee Trinity (`trinity.py`)

HF `model_type: afmoe`: Trinity Nano (`6B`), Mini (`26B`) and Large (`398B`).
Settings are read from the checkpoint's `config.json`. Recipes (Nano and Mini):
`torchtitan_recipes/models/trinity.py`, run with
`--module torchtitan_recipes.models.trinity --config trinity_{nano,mini}_{pretrain,cpt,sft,lora}`.
Point `TRINITY_NANO_HF_ASSETS_PATH` / `TRINITY_MINI_HF_ASSETS_PATH` at the
released folders. `export_lora.py --model trinity` merges a LoRA export. The
released weights are under OpenMDW-1.1.

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Numerics check below |
| Expert (EP) | Rejected (`ValueError`) |
| FSDP / HSDP, TP, SP, CP, PP | Not verified |

## HF numerics check

Released weights, packed documents of 2600 and 472 tokens, relative L2 of the
logits against HF fp32. A bf16 run passes when our error is at most 1.5x HF
bf16's own.

| Checkpoint | ours bf16 | HF bf16 | ours fp32 |
|---|---|---|---|
| Trinity Nano Base | 0.052 | 0.050 | 0.0045 |
| Trinity Nano Preview | 0.052 | 0.054 | 0.0074 |
| Trinity Mini Base | 0.062 | 0.063 | 0.0079 |
| Trinity Mini | 0.058 | 0.056 | 0.0063 |

Trinity Large is not verified. No training run has been made.

Tests (tiny random HF models): `tests/unit_tests/cpu/models/afm/test_trinity.py`.
