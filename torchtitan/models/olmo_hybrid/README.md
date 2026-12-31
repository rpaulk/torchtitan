# OLMo Hybrid

Gated DeltaNet layers with a NoPE attention layer every few layers. Flavor `7B`
(base, Instruct SFT, Instruct DPO and Think SFT checkpoints); settings come from
`config.json`. Think SFT writes `"rope_parameters": null` and is run without
RoPE; transformers needs `{"rope_theta": null}` to do the same.

## Parallelism

| Parallelism | Status |
|---|---|
| FSDP | Verified: real-weight parity on 4 GPUs; pretraining, CPT, SFT and LoRA on 8 GPUs |
| TP, CP | Raise |
| SP | Not available (needs TP) |
| PP | Not verified |
| EP | No MoE layers |

## Gated DeltaNet kernels

`gdn.py` uses Attention Gym's fused kernels on NVIDIA with float16/bfloat16
inputs (and key head dim up to 128), and a PyTorch convolution and chunked delta
rule otherwise, because those kernels do not run on ROCm or CPU. The path is
chosen from the device and dtype, not from the config: a config field would need
a per-vendor default, which torchtitan configs must not have, or would change
what NVIDIA runs today. Only the PyTorch path is verified end to end; the fused
path is not verified on NVIDIA hardware.

## HF numerics check

Real weights against transformers on ROCm (MI355X). Compared: logits of the same
checkpoint and input against transformers in float32 and bfloat16, as relative
L2 error. A bfloat16 run passes when our error against transformers float32 is
at most 1.5x that of transformers' own bfloat16 run. The scripts that ran these
checks are not in the repository.

- Base, 2048 tokens: PASS. bfloat16 logits 0.0035 (transformers bfloat16:
  0.0033); float32 logits 1e-6.
- Instruct SFT and Instruct DPO: PASS, bfloat16 logit error 0.86x and 1.01x
  transformers bfloat16's.
- Think SFT, without RoPE: float32 logits 1.1e-6; bfloat16 not recorded.

Gradients (supplementary, not a requirement), Base: bfloat16 0.027
(transformers bfloat16: 0.057); float32 9e-6.

`tests/unit_tests/cpu/models/olmo_hybrid` compares a tiny random model with
transformers in float32 and the delta rule with a step-by-step reference.
