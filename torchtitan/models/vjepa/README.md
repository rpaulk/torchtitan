# V-JEPA 2

Continued pretraining of V-JEPA 2 ViT-L/16 (256 px, 16 frames) from the
released weights, following `facebookresearch/vjepa2` (`app/vjepa`): context
encoder, predictor and EMA teacher. Attention is SDPA; parallelism is FSDP only.
The model needs a float32 `param_dtype`; the forward pass runs under bfloat16
autocast.

## Setup

Decode videos (needs `av` and `numpy`) and convert the original `.pth`:

```bash
python -m scripts.vjepa.decode_videos data_dir video.mp4 ...
python -m scripts.vjepa.convert model.pth init_ckpt
```

## Train

```bash
VJEPA_DATA_DIR=data_dir VJEPA_INIT_CKPT=init_ckpt VJEPA_MODEL_DIR=model_dir \
torchrun --nproc_per_node=4 -m torchtitan.train \
    --module torchtitan_recipes.models.vjepa --config vjepa2_vitl_continued
```

`vjepa2_vitl_short` runs 200 steps, to check a setup and a resume. The optimizer
state starts fresh; the released one is not loaded. Resume needs the same number
of GPUs. There is no Hugging Face export of trained weights.

## Check

- `scripts/vjepa/parity_meta.py` (from the repo root): one training step against the reference code
  (`VJEPA2_SRC`), loss, gradients and updated weights.
- `python -m scripts.vjepa.evaluate data_dir checkpoint ...`: loss on fixed held-out clips.
