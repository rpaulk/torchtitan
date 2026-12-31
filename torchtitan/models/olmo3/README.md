# OLMo 3

Ai2 OLMo 3 (`7B`, `32B`).

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Verified (real weights, one GPU) |
| FSDP / HSDP | Verified (7B pretrain, CPT, SFT and LoRA recipe smoke runs, 2 GPUs) |
| Tensor (TP) | Rejected (`ValueError`): Q and K are normalized across heads |
| Sequence (SP) | Declared, not verified |
| Context (CP) | Declared, not verified |
| Pipeline (PP) | Not verified |

"Declared" means the shared sharding constructors set placements for it;
it has not been run.

## HF numerics check

Compared: logits of the same checkpoint and input against HF in fp32 and bf16,
as relative L2 error. A bf16 run passes when our error against HF fp32 is at
most 1.5x HF bf16's own.

Real weights, ours bf16 vs HF bf16 and fp32, 512 tokens.

- Logits, ours / HF bf16, all PASS: 7B flex 0.0135 / 0.0107 (1.26x), 7B varlen
  0.0118 / 0.0107, 32B flex 0.0070 / 0.0075, 32B varlen 0.0065 / 0.0075.

The 32B runs capped GPU memory at 95%.

Gradients (supplementary, not a requirement), ours / HF bf16: 7B varlen
0.024 / 0.022, 7B flex 0.056 / 0.022 (median over 16 inputs 0.020, equal to HF
bf16's), 32B flex 0.040 / 0.036, 32B varlen 0.029 / 0.036.

The comparison script (`olmo3_parity.py`) is not part of this repository.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/olmo3/`, `tests/unit_tests/gpu/models/olmo3/`.
