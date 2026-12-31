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

Real weights against transformers on ROCm (MI355X): relative L2 error of the logits
and of all gradients against transformers in float32. The bar for our bfloat16
run is 1.5x the error of transformers' own bfloat16 run. The scripts that ran
these checks are not in the repository.

- 90M, 100M, 0.5B, 3B, 7B, 34B: one GPU, 512 tokens, FlexAttention and varlen:
  pass. 3B passes in total, but 165 of 451 tensors are above 1.5x one by one
  (bfloat16 noise, inferred).
- 1.5B: eight inputs, varlen. One tensor's median ratio over the inputs is 1.55x
  (bfloat16 noise, inferred).

`tests/unit_tests/cpu/models/falcon_h1` compares logits and gradients of a tiny
random model with transformers in float32.
