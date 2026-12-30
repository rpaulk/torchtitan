# Arcee Trinity training recipes

Owner: rpaulk.

Recipes for Trinity Nano (6B) and Trinity Mini (26B), from
`torchtitan/models/afmoe`. They reuse the pretrain, CPT, SFT and LoRA builders
in `common.py`; `trinity.py` names them `trinity_nano_*` and `trinity_mini_*`.

| Config | Weights | Data | Output |
| --- | --- | --- | --- |
| `<model>_pretrain` | random | C4 (streaming) | HF export |
| `<model>_cpt` | released | C4 (streaming) | HF export |
| `<model>_sft` | released | Dolly 15k, last 500 rows held out | HF export |
| `<model>_lora` | released, adapters only | Dolly 15k, last 500 rows held out | DCP export |

All attention layers use FlexAttention, and every layer is recomputed in the
backward pass. Learning rates and step counts are untuned starting points.
Trinity Large (398B) builds as flavor `398B` but has no recipe and has not been
checked against its weights.

The released weights are under OpenMDW-1.1.

## Run

Put the released checkpoints under `./assets/hf/Trinity-Nano-Base` and
`./assets/hf/Trinity-Mini-Base`, or point `TRINITY_NANO_HF_ASSETS_PATH` and
`TRINITY_MINI_HF_ASSETS_PATH` at them. The model config is read from
`config.json`, so set the variable rather than passing `--hf_assets_path`.

```bash
torchrun --nproc_per_node=4 -m torchtitan.train --module torchtitan_recipes.models.trinity --config trinity_nano_sft
torchrun --nproc_per_node=8 -m torchtitan.train --module torchtitan_recipes.models.trinity --config trinity_mini_sft
```

`HYBRID_STEPS`, `HYBRID_TEXT_DATA`, `HYBRID_CHAT_DATA` and
`HYBRID_CHAT_HELDOUT_DATA` shorten a run or use local files, as described in
`README_hybrid.md`.

## Outputs

HF exports go to `<output dir>/checkpoint_<model>_<kind>/exports/step-N` and hold
weights only: copy `config.json` and the tokenizer files from the released
checkpoint before loading one. `export_lora.py --model trinity` merges a LoRA
export of either size.

## Chat template

`trinity_chatml.jinja` is the base checkpoints' own template without its
`{% generation %}` tags.

## Tests

```bash
pytest tests/unit_tests/cpu/models/afmoe
```
