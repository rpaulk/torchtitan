# Nemotron 3

Mamba-2, attention, MLP and MoE layers. Flavors `4b`, `30b_a3b`,
`3.5_lightning_30b_a3b` and `3_super_120b_a12b` read the checkpoint's
`config.json`. The MTP head loads and exports but is not run.

## Parallelism

| Parallelism | Status |
|---|---|
| FSDP | Verified: 3 Super 120B forward and backward on real weights, 4 GPUs. Training is not verified |
| TP, EP, CP | Raise |
| SP | Not available (needs TP) |
| PP | Not verified |

## HF numerics check

Real weights against transformers on ROCm (MI355X). Compared: logits of the same
checkpoint and input against transformers in float32 and bfloat16, as relative
L2 error. A bfloat16 run passes when our error against transformers float32 is
at most 1.5x that of transformers' own bfloat16 run. The scripts that ran these
checks are not in the repository.

- 4B: one GPU, 512 tokens. FlexAttention: PASS, bfloat16 logits 0.0108
  (transformers bfloat16: 0.0107); float32 logits 3.2e-6. Varlen:
  PASS, bfloat16 logits 0.0109.
- 3 Super 120B: five inputs, 4 GPUs. Pooled logits pass; the logits of one input
  are at 1.55x, above the bar (open).
- 30B and 3.5 Lightning 30B: not verified with this code.

Gradients (supplementary, not a requirement), 4B: bfloat16 0.0335
(transformers bfloat16: 0.0346); float32 9.2e-6.

`tests/unit_tests/cpu/models/nemotron3` compares a tiny random model with
transformers in float32.

`luciole_8b` (OpenLLM-France Luciole 8B: Mamba-2, attention and MLP layers, no
MoE) also reads `config.json`. Released weights, one GPU, VarlenAttention,
relative L2 of the logits vs HF fp32: base 0.0079 ours bf16 / 0.0080 HF bf16
(2048 tokens), instruct 0.0134 / 0.0136 (512 tokens). Multi-GPU not verified.

`3_ultra_550b_a55b` (Nemotron 3 Ultra, recipes in
`torchtitan_recipes/models/nemotron3.py`) also reads `config.json`. Released
weights, 5 inputs, relative L2 of the logits vs HF fp32: ours bf16 0.022-0.060,
HF bf16 0.022-0.047 (ours at most 1.3x HF's per input); ours fp32 0.000002-0.044.
A 10-step all-bfloat16 SFT run on 32 GPUs (FSDP) completed; its loss showed no
clear trend. Open: in bfloat16 some norm-weight gradients are far from HF
(per-tensor error up to about 20x), while the pooled gradient error is no larger
than HF bf16's own.
