# gpt-oss Model in torchtitan

## Quick Start
```bash
MODULE=torchtitan_recipes.tests.models.gpt_oss CONFIG=gpt_oss_debugmodel ./run_train.sh
```

The released 20B and 120B flavors conventionally use
`assets/hf/gpt-oss-20b` and `assets/hf/gpt-oss-120b`. With
`hf_assets_path`, `build_model_config` reads the settings from its
`config.json` and, as HF does with `output_router_logits: false`, adds no
auxiliary loss unless `load_balance_loss_coeff` is set. Without a path it uses
the built-in released settings with the load-balancing loss at `1e-3`.
`output_router_logits: true` (HF's loss pooled over all layers) is rejected.

## Recipes
```bash
MODULE=torchtitan_recipes.models.gpt_oss CONFIG=gpt_oss_20b_sft ./run_train.sh
```

`gpt_oss_{20b,120b}_{pretrain,cpt,sft,lora}`. Set
`GPT_OSS_20B_HF_ASSETS_PATH` or `GPT_OSS_120B_HF_ASSETS_PATH` to use another
checkpoint folder. The released expert weights are MXFP4; they are dequantized
on load, and the HF export holds bfloat16 weights without a `config.json`, so
copy the released one and drop its `quantization_config`.

## MinervaE (not verified)

`minervae-20b` is SapienzaNLP's `MinervaE-20B-A3B` (the 20B shape with its own
vocabulary); recipes are `minervae_20b_*` in
`torchtitan_recipes.models.europe`. It is not verified: the HF comparison on the
released weights did not finish, and no training run has been made.

## Supported Features
- FSDP/HSDP, TP, EP, CP, PP
- Grouped matrix multiplication for efficient computation

With DeepEP and no expert output postprocess, router scores scale W2's input
and its per-expert bias. In the equation below, `b2` is expanded along the
routed-token dimension: each row receives its selected expert's bias, and `s`
broadcasts over that row's features.

```text
s * (W2(h) + b2) = W2(s * h) + s * b2
```

Input and bias scaling multiply in FP32 and cast back to the projection dtype.
W2 and its bias addition share the `grouped_mm` remat policy. Replaying even a
cheap bias addition after a saved W2 would require retaining W2's full routed
output; saving both avoids that dependency. Bias scaling adds pointwise
operations and reductions, with the same GEMM count as bias-free absorption.
With an expert output postprocess, scores
are applied after it instead. Other dispatchers retain post-expert scoring.
The equality holds in exact arithmetic; moving the scores changes BF16 rounding
and can change outputs and gradients.

CI already runs CP and PP on the debug model:
- `gpt_oss_pp+fsdp+cp+ep+sacop` (`gpt_oss_debugmodel_flex_fsdp2_cp2_pp2_ep4_sac`)
- `gpt_oss_pp+fsdp+ep+sacop` (varlen, B200 suite)

The attention sinks rescale the output by `sigmoid(lse - sinks)`, so training
backpropagates through the attention lse. With the default `varlen` backend
only FA4 (SM100) supports that backward, and other hardware raises a
`ValueError`; use the flex recipes (`attn_backend="flex"`) there.

Those jobs use Interleaved1F1B. The registered gpt-oss PP job
`gpt_oss_debugmodel_flex_fsdp2_cp2_pp2_ep4_sac` in
`tests/integration_tests/models.py` sets
`pipeline_parallel_schedule = "Interleaved1F1B"`.
