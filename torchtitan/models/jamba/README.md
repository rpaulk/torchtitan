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

Real weights against transformers on ROCm (MI355X): relative L2 error of the logits
and of all gradients against transformers in float32. The bar for our bfloat16
run is 1.5x the error of transformers' own bfloat16 run. The scripts that ran
these checks are not in the repository.

- Mini: one GPU, 512 tokens, FlexAttention and varlen: pass.
- 3B: eight inputs, varlen. Two tensors' median ratio over the inputs is above
  1.5x (worst 1.95x; bfloat16 noise, inferred).

`tests/unit_tests/cpu/models/jamba` compares logits and gradients of a tiny
random model with transformers in float32;
`tests/unit_tests/gpu/models/jamba` checks `parallelize` on one device.
