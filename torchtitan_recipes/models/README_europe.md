# EuroLLM, Salamandra, ALIA, MinervaE and Luciole recipes

Module `torchtitan_recipes.models.europe`. Every recipe uses FlexAttention on
all layers and reads the checkpoint's `config.json`.

| Name | Released checkpoint | Model package |
| --- | --- | --- |
| `eurollm_1_7b`, `eurollm_9b`, `eurollm_22b` | `EuroLLM-1.7B-2512`, `EuroLLM1.5-9B-Base`, `EuroLLM-22B-2512` | `llama3` (`hf_config`) |
| `salamandra_2b`, `salamandra_7b`, `alia_40b` | `salamandra-2b`, `salamandra-7b`, `ALIA-40b` | `llama3` (`hf_config`) |
| `minervae_20b` | `MinervaE-20B-A3B-Base` | `gpt_oss` (`minervae-20b`) |
| `luciole_1b`, `luciole_23b` | `Luciole-1B-Base`, `Luciole-23B-Base` | `nemotron` |
| `luciole_8b` | `Luciole-8B-Base` | `nemotron3` (`luciole_8b`) |

Configs are `<name>_pretrain`, `<name>_cpt`, `<name>_sft` and `<name>_lora`.
Luciole's SFT and LoRA are `<name>_instruct_sft` and `<name>_instruct_lora` and
start from `Luciole-*-Instruct-1.1`. The others start SFT from the base weights
with a ChatML template. Data and local files are as in `README_dense.md`.
Learning rates and step counts are untuned starting points.

```bash
EUROLLM_9B_HF_ASSETS_PATH=<checkpoint dir> torchrun --nproc_per_node=1 \
    -m torchtitan.train --module torchtitan_recipes.models.europe --config eurollm_9b_sft
```

Teuken has a model (`llama3`, `hf_config`) but no recipe: its release has no
`tokenizer.json`.
