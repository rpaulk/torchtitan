# Mistral Small 3.1, SmolLM3, Phi-4 and Granite 4.2 recipes

Owner: rpaulk.

Pretrain, continued pretrain, SFT and LoRA recipes on core TorchTitan model
code. They share `common.py` with the recipes of `OLMO3_APERTUS_RECIPES.md`.

| Model | Module | Released checkpoint |
| --- | --- | --- |
| Mistral Small 3.1 24B (text) | `torchtitan_recipes.models.mistral_small3` | `Mistral-Small-3.1-24B-Instruct-2503` |
| SmolLM3 3B | `torchtitan_recipes.models.smollm3` | `SmolLM3-3B-Base` |
| Phi-4 14B | `torchtitan_recipes.models.phi4` | `phi-4` |
| Granite 4.2 3B | `torchtitan_recipes.models.granite4` | `granite-4.2-3b` |

| Config | Weights | Data | Output |
| --- | --- | --- | --- |
| `<name>_pretrain` | random | C4 (streaming) | HF export |
| `<name>_cpt` | released | C4 (streaming) | HF export |
| `<name>_sft` | released | Dolly 15k, last 500 rows held out | HF export |
| `<name>_lora` | released, adapters only | Dolly 15k, last 500 rows held out | DCP export |

Every recipe passes `attn_backend="flex"`: FlexAttention on all layers.
Sequence length is 8192 for pretraining and 4096 for SFT and LoRA. Learning
rates and step counts are untuned starting points. Mistral's continued
pretraining uses a learning rate of 1e-6 instead of the shared 1e-5, which made
the loss worse than that of the released weights in a short check.

## Run

Run from the repository root. Each model reads its settings from the released
`config.json`, found at `./assets/hf/<checkpoint>` or at the path in the
`<NAME>_HF_ASSETS_PATH` variable, e.g. `PHI4_14B_HF_ASSETS_PATH`. Pretraining
needs only the config and tokenizer files. Set `--nproc_per_node` to the number
of GPUs; the commands below use counts suited to 288 GB GPUs.

### Mistral Small 3.1 24B (text)

```bash
torchrun --nproc_per_node=4 -m torchtitan.train \
    --module torchtitan_recipes.models.mistral_small3 --config mistral_small_3_1_24b_pretrain
torchrun --nproc_per_node=4 -m torchtitan.train \
    --module torchtitan_recipes.models.mistral_small3 --config mistral_small_3_1_24b_cpt
torchrun --nproc_per_node=4 -m torchtitan.train \
    --module torchtitan_recipes.models.mistral_small3 --config mistral_small_3_1_24b_sft
torchrun --nproc_per_node=2 -m torchtitan.train \
    --module torchtitan_recipes.models.mistral_small3 --config mistral_small_3_1_24b_lora
```

### SmolLM3 3B

```bash
torchrun --nproc_per_node=1 -m torchtitan.train \
    --module torchtitan_recipes.models.smollm3 --config smollm3_3b_pretrain
torchrun --nproc_per_node=1 -m torchtitan.train \
    --module torchtitan_recipes.models.smollm3 --config smollm3_3b_cpt
torchrun --nproc_per_node=1 -m torchtitan.train \
    --module torchtitan_recipes.models.smollm3 --config smollm3_3b_sft
torchrun --nproc_per_node=1 -m torchtitan.train \
    --module torchtitan_recipes.models.smollm3 --config smollm3_3b_lora
```

### Phi-4 14B

```bash
torchrun --nproc_per_node=2 -m torchtitan.train \
    --module torchtitan_recipes.models.phi4 --config phi4_14b_pretrain
torchrun --nproc_per_node=2 -m torchtitan.train \
    --module torchtitan_recipes.models.phi4 --config phi4_14b_cpt
torchrun --nproc_per_node=2 -m torchtitan.train \
    --module torchtitan_recipes.models.phi4 --config phi4_14b_sft
torchrun --nproc_per_node=1 -m torchtitan.train \
    --module torchtitan_recipes.models.phi4 --config phi4_14b_lora
```

### Granite 4.2 3B

```bash
torchrun --nproc_per_node=1 -m torchtitan.train \
    --module torchtitan_recipes.models.granite4 --config granite_4_2_3b_pretrain
torchrun --nproc_per_node=1 -m torchtitan.train \
    --module torchtitan_recipes.models.granite4 --config granite_4_2_3b_cpt
torchrun --nproc_per_node=1 -m torchtitan.train \
    --module torchtitan_recipes.models.granite4 --config granite_4_2_3b_sft
torchrun --nproc_per_node=1 -m torchtitan.train \
    --module torchtitan_recipes.models.granite4 --config granite_4_2_3b_lora
```

## Your own data

`examples/` holds hand-written records in the two formats:

- `pretrain_text.jsonl` (pretrain, cpt): `{"text": ...}`
- `chat_train.jsonl`, `chat_heldout.jsonl` (sft, lora):
  `{"instruction": ..., "context": ..., "response": ...}`; `context` may be empty.

`RECIPE_TRAIN_FILE` replaces the training data and
`RECIPE_HELDOUT_FILE` the held-out data of SFT and LoRA. For example:

```bash
E=torchtitan_recipes/models/examples
RECIPE_TRAIN_FILE=$E/pretrain_text.jsonl \
    torchrun --nproc_per_node=1 -m torchtitan.train \
    --module torchtitan_recipes.models.granite4 --config granite_4_2_3b_cpt
RECIPE_TRAIN_FILE=$E/chat_train.jsonl RECIPE_HELDOUT_FILE=$E/chat_heldout.jsonl \
    torchrun --nproc_per_node=1 -m torchtitan.train \
    --module torchtitan_recipes.models.granite4 --config granite_4_2_3b_sft
```

The example records show the format and are far too few to train a model.

## Chat formats

- Mistral Small 3.1 and Phi-4 use the checkpoint's own chat template. Mistral's
  adds a long default system prompt containing the current date.
- Granite 4.2 uses the checkpoint's template with `enable_thinking=false`. Pass
  the same setting when serving a fine-tuned model.
- The SmolLM3 base checkpoint has no chat template, so
  `chat_templates/smollm3_chatml.jinja` is a plain ChatML template written for
  these recipes. It is not the template of the SmolLM3 instruct release. Copy it
  to `chat_template.jinja` in an SFT export before serving it.

## Outputs

Exports go to `<output dir>/checkpoint_<name>_<kind>/exports/step-N`. HF exports
hold weights only: copy `config.json` and the tokenizer files from the released
checkpoint before loading one. The Mistral export holds the text model only, not
the vision encoder. These recipes have no script that merges a LoRA export.

## Tests

```bash
pytest tests/unit_tests/cpu/recipes/test_dense_recipes.py
```

The token id test is skipped for models whose `<NAME>_HF_ASSETS_PATH` is unset.
