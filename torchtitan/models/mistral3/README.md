# Mistral 3

Text model of Mistral Small 3.1 (`24B`) and Apriel 1.6 (`15B`). Vision is not ported.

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

Gate: relative L2 error against HF fp32 for logits and total gradient; it
passes when ours is at most 1.5x HF bf16's own error.

Real weights, ours bf16 vs HF bf16 and fp32.

- 24B, 512 tokens, FlexAttention / varlen: PASS. Logits 0.010 / 0.010 (HF bf16
  0.011), gradients 0.028 / 0.025 (HF bf16 0.024). The HF export round trip of the
  text tensors is exact.
- 15B, 1024 tokens, FlexAttention: PASS. Gradient error is 0.95x HF bf16's; 13 of
  435 tensors exceed 1.5x.

The comparison script (`mistral3_parity.py`, `wave_marin/parity.py`) is not part of this repository.

No training run of 15B has been made.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/mistral3/`.
