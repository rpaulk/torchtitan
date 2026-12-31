# Jamba2

Mamba-1 layers with a GQA layer every few layers; Mini has MoE feed-forwards.
Flavors 3B and Mini; settings come from the checkpoint's `config.json`.

## Parallelism

| Parallelism | Status |
|---|---|
| FSDP | Verified: 3B pretraining, CPT, SFT and LoRA on 4 GPUs. Mini is not verified |
| TP, CP, EP | Raise |
| SP | Not available (needs TP) |
| PP | Not verified |

## HF numerics check

Real weights against transformers on ROCm (MI355X). Compared: logits of the same
checkpoint and input against transformers in float32 and bfloat16, as relative
L2 error. A bfloat16 run passes when our error against transformers float32 is
at most 1.5x that of transformers' own bfloat16 run. The scripts that ran these
checks are not in the repository.

- Mini: one GPU, 512 tokens, FlexAttention and varlen:
  PASS. bfloat16 logits 0.0101 / 0.0102 (transformers bfloat16: 0.0118).
- 3B: eight inputs, FlexAttention and varlen: PASS, bfloat16 logit error
  0.92x to 1.08x transformers bfloat16's.

`tests/unit_tests/cpu/models/jamba` compares logits (and the
state-dict round trip) of a tiny random model with transformers in float32;
`tests/unit_tests/gpu/models/jamba` checks `parallelize` on one device.
