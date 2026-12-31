# Falcon-H1

Attention and Mamba-2 in every layer. Flavors 90M to 34B; settings come from the
checkpoint's `config.json`.

## Parallelism

| Parallelism | Status |
|---|---|
| FSDP | Verified: 1.5B pretraining, CPT, SFT and LoRA on 4 GPUs |
| TP, CP | Raise |
| SP | Not available (needs TP) |
| PP | Not verified |
| EP | No MoE layers |

## HF numerics check

Real weights against transformers on ROCm (MI355X). Compared: logits of the same
checkpoint and input against transformers in float32 and bfloat16, as relative
L2 error. A bfloat16 run passes when our error against transformers float32 is
at most 1.5x that of transformers' own bfloat16 run. The scripts that ran these
checks are not in the repository.

- 90M, 100M, 0.5B, 3B, 7B, 34B: one GPU, 512 tokens, FlexAttention and varlen:
  PASS. bfloat16 logits are 0.0035 to 0.0050, each at or below transformers
  bfloat16 (0.0039 to 0.0054).
- 1.5B: eight inputs, FlexAttention and varlen: PASS, bfloat16 logit error
  0.92x to 0.95x transformers bfloat16's.

`tests/unit_tests/cpu/models/falcon_h1` compares logits (and the state-dict round
trip) of a tiny random model with transformers in float32.
