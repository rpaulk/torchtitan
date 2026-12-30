# Llama 4

Scout (`17B-16E`) and Maverick (`17B-128E`), base and Instruct. Every setting is read from the
checkpoint's `config.json`; pass `hf_assets_path`. The weights are under the Llama 4 Community
License and are gated on Hugging Face.

```bash
hf download meta-llama/Llama-4-Scout-17B-16E --local-dir assets/hf/Llama-4-Scout-17B-16E
```

Recipes: `torchtitan_recipes/models/llama4.py`.

## What is ported

- The text model and, with `enable_vision=True`, the vision tower and projector
  (`Llama4MultimodalModel`). Its `pixel_values` are the tiles the HF image processor returns.
- FlexAttention (default) and varlen. Positions, attention chunks and the attention temperature
  are counted within each packed document.
- HF checkpoint load and export. A text-only export copies the vision weights of its source.

## Not ported

- The image processor (tiling, resizing, image placeholder expansion) and multimodal training
  data: the recipes train text only.
- KV-cache generation.
- Context parallelism, and tensor or sequence parallelism of the vision tower (untested).
- `attention_dropout`, `attention_bias`, `router_jitter_noise` and more than one expert per token:
  no released checkpoint sets them, and they raise.
- HF's router auxiliary loss is not part of its causal-LM loss; `load_balance_loss_coeff` adds
  TorchTitan's load-balancing loss instead.
- The released context lengths (Scout Instruct: 10M) are capped at 262144 by default; pass
  `seq_len` to change it.
