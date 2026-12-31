# DiffusionGemma

Native torchtitan port of `google/diffusiongemma-26B-A4B-it` (transformers
`DiffusionGemmaForBlockDiffusion`), built on `models/gemma4`: a block-diffusion
encoder-decoder over one set of weights. Text and images in, text out.

## Files

| File | Content |
|---|---|
| `model.py` | encoder and decoder passes, K/V cache, attention, self-conditioning |
| `generate.py` | block-diffusion sampling (entropy-bounded, adaptive stopping) |
| `objective.py` | batch of the training objective (loss and collator: `torchtitan_recipes/models/diffusiongemma_loss.py`) |
| `flavors.py` | settings, read from the checkpoint's `config.json` |
| `state_dict_adapter.py` | HF keys, both directions |

## Download

```bash
hf download google/diffusiongemma-26B-A4B-it --local-dir assets/hf/diffusiongemma-26B-A4B-it
```

## Generate

```python
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.diffusion_gemma import build_model_config
from torchtitan.models.diffusion_gemma.generate import generate, SamplingConfig

config = build_model_config(
    "26b_a4b", parallelism=ParallelismConfig(), seq_len=4096, hf_assets_path=path
)
# Build on meta, cast to bfloat16, to_empty on the GPU, init_states, then load the
# safetensors through model.state_dict_adapter_cls(config, path).from_hf.
tokens = generate(model, prompt_ids, SamplingConfig.from_hf(path))
```

`seq_len` bounds prompt plus generated tokens.

## Train

```bash
MODULE=torchtitan_recipes.models.diffusiongemma \
CONFIG=diffusiongemma_26b_a4b_it_sft ./run_train.sh
```

The loss is not from the model release: transformers ships none. It is
`compute_loss` of TRL's `examples/sft_diffusion_gemma/sft_diffusion_gemma.py`
(block selection, uniform-token corruption, self-conditioning on half of the
examples, canvas cross-entropy plus an autoregressive encoder co-loss), with its
hyperparameters and a frozen MoE router.

TRL's reference run is a LoRA fine-tune; this recipe is its full fine-tuning
branch, because LoRA is not ported (the reference gives the encoder and decoder
separate adapters on the shared weights).

**Do not use these hyperparameters for a real full fine-tune.** In a 100-step
check, held-out TRL loss fell (8.03 to 1.37) but correct answers on 16 held-out
GSM8K questions fell from 15 to 6. The same fine-tune in transformers with TRL's
`compute_loss` did the same (loss 1.23, 3 of 16), so this comes from the recipe,
not the port.

## Precision notes (ROCm, torch 2.17 dev)

- SDPA with a `[1, K]` boolean mask left to broadcast returns wrong bfloat16
  results when it hides keys (about 30% relative error on random data). Masks
  here always have one row per query.
- Compiled FlexAttention has no valid kernel for the global layers (head_dim
  512) under 128 query tokens; those passes use SDPA.
- The model amplifies rounding strongly: in bfloat16, transformers' own encoder
  states differ from its float32 ones by 10-50%.

## Parallelism

FSDP only. Verified: SFT training on 4 GPUs. Tensor, expert, context and
pipeline parallelism raise; sequence parallelism needs tensor parallelism.

## HF numerics check

Real weights against transformers on ROCm (MI355X), one GPU:

- float32 with SDPA: canvas logits equal to transformers;
- float32 with FlexAttention: within the spread of transformers' own float32
  variants (KL below 1e-5);
- bfloat16 with SDPA: as far from float32 as transformers in bfloat16;
- loss of the training objective without padding: matches in float32.

Gradients (supplementary, not a requirement):
those of the training objective without padding match in float32.

Open: bfloat16 FlexAttention with padding is at 1.8x on one short input. The
scripts that ran these checks are not in the repository;
`tests/unit_tests/cpu/models/diffusion_gemma` compares tiny random models with
transformers.

## Not supported

Batch sizes above one and packed documents; LoRA; TRL's `mean_loo` prediction type; video and
audio (the HF model takes neither); static/offloaded caches, streaming and
`torch.compile` of the sampling loop; accelerator graph capture.
