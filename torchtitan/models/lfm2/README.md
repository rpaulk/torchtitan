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

Real weights against transformers on ROCm (MI355X). Compared: logits of the same
checkpoint and input against transformers in float32 and bfloat16, as relative
L2 error. A bfloat16 run passes when our error against transformers float32 is
at most 1.5x that of transformers' own bfloat16 run. The scripts that ran these
checks are not in the repository.

- 1.2B (Instruct and Base): 2560 tokens in three packed documents: PASS.
  bfloat16 FlexAttention logits 0.0142 (transformers bfloat16: 0.0144); float32
  logits 4.4e-6.
- 230M, 350M, 2.6B, 8B-A1B and 24B-A2B: one GPU, 512 tokens, FlexAttention and
  varlen: PASS. bfloat16 logits, FlexAttention (transformers bfloat16): 230M
  0.011 (0.012), 350M 0.015 (0.017), 2.6B 0.018 (0.018), 8B-A1B 0.115 (0.128),
  24B-A2B 0.217 (0.239).

Gradients (supplementary, not a requirement), 1.2B: bfloat16 0.0143
(transformers bfloat16: 0.0151); float32 1.9e-5.

`tests/unit_tests/cpu/models/lfm2` compares tiny random models with transformers
in float32; `tests/unit_tests/gpu/models/lfm2` checks the MoE model under
`parallelize` on one device.
