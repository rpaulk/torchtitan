# Gemma-4

Gemma-4 is Google's open-weight model family featuring a hybrid attention architecture (sliding-window FlexAttention with periodic global SDPA attention), GeGLU feed-forward networks, and tied embeddings.

## Model Variants

| CONFIG | Flavor | Architecture | Layers | Dim | Heads (Q / KV) | Global KV Heads | Sliding Window | Context Length |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `gemma4_debugmodel` | `debugmodel` | Dense (Testing) | 6 | 64 | 4 / 2 | 1 | 8 | 4,096 |
| `gemma4_e2b` | `e2b` | Edge Dense | 35 | 1,536 | 8 / 1 | 1 | 512 | 131,072 |
| `gemma4_e4b` | `e4b` | Edge Dense | 42 | 2,560 | 8 / 2 | 2 | 512 | 131,072 |
| `gemma4_12b` | `12b` | Dense | 48 | 3,840 | 16 / 8 | 1 | 1,024 | 262,144 |
| `gemma4_26b_a4b` | `26b_a4b` | Mixture-of-Experts | 30 | 2,816 | 16 / 8 | 2 | 1,024 | 262,144 |
| `gemma4_31b` | `31b` | Dense | 60 | 5,376 | 32 / 16 | 4 | 1,024 | 262,144 |

### Instruction-tuned (`-it`) variants

Each flavor also has an instruction-tuned recipe named `gemma4_<flavor>_it`
(`gemma4_debugmodel_it`, `gemma4_e2b_it`, `gemma4_e4b_it`, `gemma4_12b_it`,
`gemma4_26b_a4b_it`, `gemma4_31b_it`). The instruction-tuned checkpoints share
the **exact architecture** of their base counterpart — only the released
weights, tokenizer, and chat template differ — so each `_it` recipe reuses its
base recipe and base model flavor (mirroring how llama3's `sft_debugmodel`
reuses the `debugmodel` flavor). Select the instruction-tuned lineage by
pointing `--hf_assets_path` / `--checkpoint.initial_load_path` at the
corresponding `google/gemma-4-<flavor>-it` weights when training. Checkpoint
conversion uses the base size flavor (e.g. `--model_flavor 12b`).

## Download Tokenizer

```bash
python scripts/download_hf_assets.py --repo_id google/gemma-4-12b --assets tokenizer
```

The recipes expect tokenizer assets under `./assets/hf/gemma-4-<flavor>`.

## Training

```bash
# Debug model (functionality testing)
MODULE=torchtitan_recipes.tests.models.gemma4 CONFIG=gemma4_debugmodel ./run_train.sh

# Full training run (e.g. Gemma-4 12B)
MODULE=torchtitan_recipes.models.gemma4 CONFIG=gemma4_12b ./run_train.sh

# Instruction-tuned (-it) variant (continue from the -it checkpoint)
MODULE=torchtitan_recipes.models.gemma4 CONFIG=gemma4_12b_it ./run_train.sh \
  --hf_assets_path <gemma-4-12b-it_dir> \
  --checkpoint.initial_load_in_hf \
  --checkpoint.initial_load_path <gemma-4-12b-it_dir>
```

## HF numerics check

```bash
python -m scripts.checkpoint_conversion.numerical_tests_gemma4 \
  --hf_model_path ./assets/hf/gemma-4-E2B --model_flavor e2b --device cpu
```

The script loads the HF safetensors into the multimodal model through its state dict adapter (strict),
runs a text, an image and (E2B, E4B, 12B) an audio prompt from the HF processor through both models,
and fails if the KL divergence of the logits exceeds `--max_kl` (default 1e-4).

Results with `transformers` 5.27.1, torch 2.16 nightly, CPU, fp32, base checkpoints:

| Size | Text KL | Image KL | Audio KL | Max logit diff |
| --- | --- | --- | --- | --- |
| E2B | 0 | 0 | 0 | 0 |
| E4B | 0 | 0 | 0 | 0 |
| 12B | 0 | 0 | 0 | 0 |
| 26B-A4B | 0 | 3.7e-9 | - | 5.0e-3 (image) |
| 31B | 0 | 0 | - | 0 |

## Verification status

- The released flavors match the released `config.json` files (`test_gemma4_hf_config.py`).
- Every text and multimodal weight round-trips through the adapter bit for bit.
- Selective and full activation remat give the gradients of no remat, bit for bit (debug models, CPU).
- Parallelisms: TP and SP are declared and type-checked on one GPU with a fake process group. The
  integration tests `gemma4_fsdp` (8 GPUs) and `gemma4_moe_fsdp+tp+sp` (4 GPUs) are defined but have
  not been run, so no parallelism is verified on real ranks yet.
- Not verified: training convergence, multi-node runs, MI355X/ROCm.

Known issue: on 31B in fp32, the first backward pass in a process has produced NaN or very large gradients,
in HF as well as in this port. The cause is unknown.

## Multimodal training

`Gemma4MultimodalModel` trains through `preprocess_inputs`, with the HF processor's media tensors
(`pixel_values`, `image_position_ids`, `input_features`, ...) passed as microbatch `model_kwargs`. It has a
FLOPs estimator and remat containers for the encoders. There is no multimodal data pipeline yet.

## Not yet ported

- Context, pipeline and expert parallelism raise `ValueError`; the multimodal model also rejects TP.
- A layer needs its KV head count divisible by TP, or equal to 1.

## Tests

```bash
pytest tests/unit_tests/cpu/models/gemma4
pytest tests/unit_tests/gpu/models/gemma4
```

Real-weight tests are skipped unless the checkpoints are present. Set `GEMMA4_WEIGHTS_DIR`, `GEMMA4_WEIGHTS` and
`GEMMA4_MODELS_ROOT` to the folder holding the `gemma-4-*` directories. Two tests also need an opt-in:
`GEMMA4_EXPORT_REAL` for `test_real_export` and `GEMMA4_MM_REAL` for `test_real_multimodal_model`. Each takes a
comma-separated list of sizes from `e2b`, `e4b`, `12b`, `26b_a4b`, `31b`, for example
`GEMMA4_EXPORT_REAL=e2b,e4b,12b,26b_a4b,31b`. Any other value (such as `1`) selects no size, so every case skips.

## HF export of vision/audio weights

The multimodal model holds every released weight, so its export is complete. A text-only run holds only
`model.language_model.*`, so its HF export (`checkpointer.last_save_in_hf`) cannot take images or audio.
Add the pretrained vision/audio weights, unchanged, from the HF checkpoint the run started from:

```bash
python -m scripts.checkpoint_conversion.gemma4_add_towers \
  --source <HF checkpoint the run loaded> --export <exported HF dir>
```

Text-only training does not adapt these weights. The script raises if the source has no vision/audio
weights, if the export already has them, or if the source is another Gemma 4 size.

- The conversion scripts copy them from `--hf_assets_path`, so pass the checkpoint the run started from:
  base and `-it` projectors differ.
- Copied weights keep their released dtype (bfloat16), whatever `export_dtype` is.
- Exports hold safetensors only; copy `config.json` and the processor files from the source. Without
  a `model.safetensors.index.json` in `hf_assets_path`, the export has none either and `transformers`
  will not find it: rename a single file to `model.safetensors`, or write an index for several.
- The unused k/v weights E2B/E4B store for KV-shared layers are not exported.

## HuggingFace Checkpoint Conversion

Convert checkpoints between Hugging Face format and TorchTitan DCP format using [`Gemma4StateDictAdapter`](./state_dict_adapter.py):

```bash
python scripts/checkpoint_conversion/convert_from_hf.py \
  --model_name gemma4 \
  --model_flavor 12b \
  --hf_checkpoints_dir <hf_checkpoints_dir> \
  --dcp_output_dir <dcp_output_dir>
```
