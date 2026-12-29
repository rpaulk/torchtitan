# LFM2.5, Falcon-H1 and Jamba2 training recipes

Owner: rpaulk.

Recipes for three models whose layers are not all attention. They reuse the
pretrain, CPT, SFT and LoRA builders in `common.py`.

| Model | Module | `<model>` | Released checkpoint | Attention layers |
| --- | --- | --- | --- | --- |
| LFM2.5 1.2B | `lfm2` | `lfm2_1_2b` | `LiquidAI/LFM2.5-1.2B-Base` | 6 of 16, the rest short convolutions |
| Falcon-H1 1.5B | `falcon_h1` | `falcon_h1_1_5b` | `tiiuae/Falcon-H1-1.5B-Base` | all 24, in parallel with Mamba-2 |
| Jamba2 3B | `jamba` | `jamba2_3b` | `ai21labs/AI21-Jamba2-3B` | 2 of 28, the rest Mamba-1 |

| Config | Weights | Data | Output |
| --- | --- | --- | --- |
| `<model>_pretrain` | random | C4 (streaming) | HF export |
| `<model>_cpt` | released | C4 (streaming) | HF export |
| `<model>_sft` | released | Dolly 15k, last 500 rows held out | HF export |
| `<model>_lora` | released, adapters only | Dolly 15k, last 500 rows held out | DCP export |

All attention layers use FlexAttention, and every layer is recomputed in the
backward pass (`FullActivationRematConfig`); the Mamba mixers need that for
memory. Learning rates and step counts are untuned starting points. Falcon-H1
and Jamba support data parallelism only, not tensor or context parallelism.

## Run

Put the released checkpoints under `./assets/hf/<checkpoint name>`, or point
`LFM2_1_2B_HF_ASSETS_PATH`, `FALCON_H1_1_5B_HF_ASSETS_PATH` and
`JAMBA2_3B_HF_ASSETS_PATH` at them. The model config is read from
`config.json`, so set the variable rather than passing `--hf_assets_path`.

```bash
# LFM2.5 1.2B
torchrun --nproc_per_node=4 -m torchtitan.train --module torchtitan_recipes.models.lfm2 --config lfm2_1_2b_pretrain
torchrun --nproc_per_node=4 -m torchtitan.train --module torchtitan_recipes.models.lfm2 --config lfm2_1_2b_cpt
torchrun --nproc_per_node=4 -m torchtitan.train --module torchtitan_recipes.models.lfm2 --config lfm2_1_2b_sft
torchrun --nproc_per_node=4 -m torchtitan.train --module torchtitan_recipes.models.lfm2 --config lfm2_1_2b_lora

# Falcon-H1 1.5B
torchrun --nproc_per_node=4 -m torchtitan.train --module torchtitan_recipes.models.falcon_h1 --config falcon_h1_1_5b_pretrain
torchrun --nproc_per_node=4 -m torchtitan.train --module torchtitan_recipes.models.falcon_h1 --config falcon_h1_1_5b_cpt
torchrun --nproc_per_node=4 -m torchtitan.train --module torchtitan_recipes.models.falcon_h1 --config falcon_h1_1_5b_sft
torchrun --nproc_per_node=4 -m torchtitan.train --module torchtitan_recipes.models.falcon_h1 --config falcon_h1_1_5b_lora

# Jamba2 3B
torchrun --nproc_per_node=4 -m torchtitan.train --module torchtitan_recipes.models.jamba --config jamba2_3b_pretrain
torchrun --nproc_per_node=4 -m torchtitan.train --module torchtitan_recipes.models.jamba --config jamba2_3b_cpt
torchrun --nproc_per_node=4 -m torchtitan.train --module torchtitan_recipes.models.jamba --config jamba2_3b_sft
torchrun --nproc_per_node=4 -m torchtitan.train --module torchtitan_recipes.models.jamba --config jamba2_3b_lora
```

## Local data

`examples_hybrid/` has a few hand-written records in each format. They show the
format and check that a recipe runs; they are far too few to train on.

| Variable | File | Row |
| --- | --- | --- |
| `HYBRID_TEXT_DATA` | `text.jsonl` | `{"text"}` |
| `HYBRID_CHAT_DATA` | `chat.jsonl` | `{"instruction", "context", "response"}` |
| `HYBRID_CHAT_HELDOUT_DATA` | `chat_heldout.jsonl` | as above, for validation |

A file needs at least one row per data-parallel rank. `HYBRID_STEPS` shortens a
run; `torchtitan.train` takes no config overrides on the command line.

```bash
E=torchtitan_recipes/models/examples_hybrid
HYBRID_STEPS=4 HYBRID_CHAT_DATA=$E/chat.jsonl HYBRID_CHAT_HELDOUT_DATA=$E/chat_heldout.jsonl \
torchrun --nproc_per_node=4 -m torchtitan.train \
    --module torchtitan_recipes.models.lfm2 --config lfm2_1_2b_sft

HYBRID_STEPS=4 HYBRID_TEXT_DATA=$E/text.jsonl \
torchrun --nproc_per_node=4 -m torchtitan.train \
    --module torchtitan_recipes.models.jamba --config jamba2_3b_cpt
```

## Outputs

HF exports go to `<output dir>/checkpoint_<model>_<kind>/exports/step-N` and hold
weights only: copy `config.json` and the tokenizer files from the released
checkpoint before loading one. LoRA checkpoints hold only the adapters, and the
final export is a full DCP model. `export_lora.py --model <module>` merges it.

## Chat templates

- `lfm2_chatml.jinja`: plain ChatML. It renders text-only chats without tools as
  the released LFM2.5 template does.
- `falcon_h1_base.jinja`: the base checkpoint has no chat template and no ChatML
  tokens, so turns use its `<|start_header_id|>` / `<|eot_id|>` tokens. This is
  not the Instruct release's format. Copy the file to `chat_template.jinja` in
  an export and set `<|eot_id|>` as a stop token before serving it.
- `jamba2_instruct.jinja`: the template of `ai21labs/AI21-Jamba2-3B` (Apache 2.0).

## Tests

```bash
pytest tests/unit_tests/cpu/recipes/test_hybrid_recipes.py
```

The tokenizer tests run when the three `*_HF_ASSETS_PATH` variables are set.
