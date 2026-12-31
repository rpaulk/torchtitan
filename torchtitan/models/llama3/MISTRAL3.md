# Mistral 3

Text model of Mistral Small 3.1 (`24B`), Apriel 1.6 (`15B`), Devstral
Small 2 (`devstral2_small_24B`) and Mistral Medium 3.5 (`medium3_5_128B`).
`mistral3_multimodal.py` adds the Pixtral tower (`build_multimodal_config`):
forward/backward only, not wired into the data pipelines.

## Not verified

- **Mistral Medium 3.5** (text and vision): on real weights the bf16 gradient
  error vs HF fp32 was 1.7x HF bf16's own for text (0.811 vs 0.471) and 1.4x for
  images (0.490 vs 0.346), and the fp32 comparison runs crashed. No training run.
- **Devstral Small 2 vision**: image bf16 gradient error 0.766 (HF bf16 0.819)
  was measured before this code moved here; logits are not recorded, and it has
  not been rerun since. No training run.

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Verified (real weights, one GPU) |
| FSDP / HSDP | Verified (24B pretrain, CPT, SFT and LoRA recipe smoke runs, 2 GPUs) |
| Tensor (TP) | Declared, not verified |
| Sequence (SP) | Declared, not verified |
| Context (CP) | Declared, not verified |
| Pipeline (PP) | Not verified |

"Declared" means the shared sharding constructors set placements for it;
it has not been run.

## HF numerics check

Compared: logits of the same checkpoint and input against HF in fp32 and bf16,
as relative L2 error. A bf16 run passes when our error against HF fp32 is at
most 1.5x HF bf16's own.

Real weights, ours bf16 vs HF bf16 and fp32.

- 24B, 512 tokens, FlexAttention / varlen: PASS. Logits 0.010 / 0.010 (HF bf16
  0.011). The HF export round trip of the text tensors is exact.
- 15B, 1024 tokens, FlexAttention: PASS. Logits 0.0124 (HF bf16 0.0139).

Gradients (supplementary, not a requirement): 24B 0.028 / 0.025 (HF bf16
0.024); 15B 0.95x HF bf16's error.

- Devstral Small 2: PASS. Logits against HF fp32: ours bf16 0.0156, HF bf16
  0.037; ours fp32 4.6e-6. Multi-GPU runs are not verified.

The comparison script (`mistral3_parity.py`, `wave_marin/parity.py`) is not part of this repository.

No training run of 15B has been made.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/llama3/test_mistral3.py` `test_devstral2.py` and `test_mistral3_medium.py`.
