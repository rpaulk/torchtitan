# Marin, Apriel and Rnj recipes

Pretrain, continued pretrain, SFT and LoRA recipes on core TorchTitan model
code, built on `common.py` like those of `DENSE_RECIPES.md`.

| Model | Recipe prefix | Module | Released checkpoint |
| --- | --- | --- | --- |
| Marin 8B | `marin_8b` | `torchtitan_recipes.models.marin` | `marin-8b-base` |
| Marin 8B Instruct (SFT and LoRA only) | `marin_8b_instruct` | `torchtitan_recipes.models.marin` | `marin-8b-instruct` |
| Marin 32B | `marin_32b` | `torchtitan_recipes.models.marin` | `marin-32b-base` |
| Rnj-1 8B | `rnj1_8b` | `torchtitan_recipes.models.rnj1` | `rnj-1` |
| Rnj-1.5 8B Instruct | `rnj1_5_8b` | `torchtitan_recipes.models.rnj1` | `rnj-1.5-instruct` |
| Apriel 1.6 15B Thinker (text) | `apriel_1_6_15b` | `torchtitan_recipes.models.apriel` | `Apriel-1.6-15b-Thinker` |

Each prefix takes `_pretrain` (random weights, C4), `_cpt`, `_sft` and `_lora`
(Dolly 15k). All use FlexAttention on all layers. Rnj-1.5's block-local layers
have no other backend. Marin trains at its released 4096 tokens for
pretraining too. Learning rates and step counts are untuned starting points.

Run from the repository root. Each model reads its settings from the released
`config.json`, found at `./assets/hf/<checkpoint>` or at the path in the
`<PREFIX>_HF_ASSETS_PATH` variable, e.g. `RNJ1_5_8B_HF_ASSETS_PATH`.

```bash
torchrun --nproc_per_node=1 -m torchtitan.train \
    --module torchtitan_recipes.models.rnj1 --config rnj1_5_8b_cpt
```

A LoRA checkpoint is merged into an HF checkpoint by `export_lora.py`, with
`--model marin|rnj1|apriel` and, for `marin` and `rnj1`, `--name <prefix>`.

Notes:

- Apriel's Pixtral vision tower is not ported: training is text only, and an HF
  export copies the vision weights of the checkpoint the run started from.
- Set `RECIPE_TRAIN_FILE` (and `RECIPE_HELDOUT_FILE`) to train on local files
  in the formats of `examples/`.
