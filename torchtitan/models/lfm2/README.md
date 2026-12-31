# LFM2 / LFM2.5

GQA layers and short causal depthwise-conv layers; 8B-A1B and 24B-A2B have MoE
feed-forwards. Settings come from the checkpoint's `config.json`.

## Parallelism

| Parallelism | Status |
|---|---|
| FSDP | Verified: 1.2B pretraining, CPT, SFT and LoRA on 4 GPUs. MoE sizes are not verified on real weights |
| TP, EP | Raise |
| CP | Raises: a conv layer would lose its history at each shard boundary |
| SP | Not available (needs TP) |
| PP | Not verified |

## HF numerics check

Real weights against transformers on ROCm (MI355X): relative L2 error of the logits
and of all gradients against transformers in float32. The bar for our bfloat16
run is 1.5x the error of transformers' own bfloat16 run. The scripts that ran
these checks are not in the repository.

- 1.2B (Instruct and Base): 2560 tokens in three packed documents. bfloat16
  FlexAttention logits 0.0142 (transformers bfloat16: 0.0144), gradients 0.0143
  (0.0151); float32 logits 4.4e-6, gradients 1.9e-5.
- 230M, 350M, 2.6B, 8B-A1B and 24B-A2B: one GPU, 512 tokens, FlexAttention and
  varlen: pass.

`tests/unit_tests/cpu/models/lfm2` compares tiny random models with transformers
in float32; `tests/unit_tests/gpu/models/lfm2` checks the MoE model under
`parallelize` on one device.
