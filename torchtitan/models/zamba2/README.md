# Zamba2

Mamba-2 layers, nine of which also run one of two shared attention + MLP blocks
with per-layer adapters. Flavor `2.7B`; settings come from the checkpoint's
`config.json`.

## Parallelism

| Parallelism | Status |
|---|---|
| FSDP | Supported; not verified on multiple GPUs |
| TP, CP, PP | Raise |
| SP | Not available (needs TP) |
| EP | No MoE layers |

## HF numerics check

Real weights against transformers on ROCm (MI355X). Compared: logits of the same
checkpoint and input against transformers in float32 and bfloat16, as relative
L2 error. A bfloat16 run passes when our error against transformers float32 is
at most 1.5x that of transformers' own bfloat16 run. The scripts that ran these
checks are not in the repository.

- 2.7B: one GPU, 512 tokens: PASS. bfloat16 logits 0.0115 (transformers
  bfloat16: 0.0116); float32 FlexAttention logits 2.1e-6.

Gradients (supplementary, not a requirement): bfloat16 0.046 with
FlexAttention and 0.053 with varlen (transformers bfloat16: 0.043); float32
FlexAttention 6.5e-6.

`tests/unit_tests/cpu/models/zamba2` compares a tiny random model with
transformers in float32; `tests/unit_tests/gpu/models/zamba2` checks
`parallelize` on one device.
