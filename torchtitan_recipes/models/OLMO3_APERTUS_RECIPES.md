# Open-model training recipes

Owner: rpaulk.

Training recipes for openly released models that run on core TorchTitan model code.

| Model | Module | Released checkpoint |
| --- | --- | --- |
| OLMo 3 7B | `torchtitan_recipes.models.olmo3` | `allenai/Olmo-3-1025-7B` |
| Apertus 8B | `torchtitan_recipes.models.apertus` | `swiss-ai/Apertus-8B-2509` |

## Recipes

`<model>` is `olmo3_7b` or `apertus_8b`.

| Config | Weights | Data | Output |
| --- | --- | --- | --- |
| `<model>_pretrain` | random | C4 (streaming) | HF export |
| `<model>_cpt` | released | C4 (streaming) | HF export |
| `<model>_sft` | released | Dolly 15k, last 500 rows held out | HF export |
| `<model>_lora` | released, adapters only | Dolly 15k, last 500 rows held out | DCP export, then `export_lora` |

Attention uses FlexAttention. Learning rates and step counts are untuned starting
points.

## Run

Put the released checkpoint at `./assets/hf/<checkpoint name>`, or point
`OLMO3_7B_HF_ASSETS_PATH` / `APERTUS_8B_HF_ASSETS_PATH` at it. The model config
is read from its `config.json`, so set the variable rather than passing
`--hf_assets_path`.

```bash
torchrun --nproc_per_node=4 -m torchtitan.train \
    --module torchtitan_recipes.models.olmo3 --config olmo3_7b_sft
```

The SFT and LoRA exports of the weights go to
`<output dir>/checkpoint_<model>_<kind>/exports/step-N`. Merge a LoRA export with:

```bash
python -m torchtitan_recipes.models.export_lora --model olmo3 \
    --input_dir outputs/checkpoint_olmo3_7b_lora/exports/step-1000 \
    --output_dir merged_hf --hf_assets_path ./assets/hf/Olmo-3-1025-7B
```

The merged weights are fp32. The HF exports of the other recipes hold weights
only: copy `config.json` and the tokenizer files from the released checkpoint
before loading one.

## Chat templates

The released base checkpoints have no chat template, so `chat_templates/` holds
the templates of the matching instruct releases (both Apache 2.0):

- `olmo3_instruct.jinja`: `allenai/Olmo-3-7B-Instruct`
- `apertus_instruct.jinja`: `swiss-ai/Apertus-8B-Instruct-2509`. Its default
  system prompt contains the current date, so SFT tokens change from day to day.

An exported SFT checkpoint does not carry the template: copy the file to
`chat_template.jinja` in the export before serving it. For Apertus also set the
end-of-turn token, `<|assistant_end|>`, as a stop token.

## Tests

```bash
pytest tests/unit_tests/cpu/recipes/test_olmo3_apertus_recipes.py
```
