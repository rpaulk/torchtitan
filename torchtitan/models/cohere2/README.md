# Cohere2

Cohere Command R7B (`7B`). The weights are CC-BY-NC 4.0 (non-commercial).

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Verified as part of the FSDP run below |
| FSDP / HSDP | Verified (real weights, 4 GPUs) |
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

Command R7B under 4-GPU FSDP, 6144 tokens, ours bf16 (FlexAttention and varlen)
and fp32 (FlexAttention) vs HF bf16 and fp32: PASS.

| Ours | Logit error / HF bf16's | Gradients (supplementary, not a requirement), error / HF bf16's |
|---|---|---|
| bf16 flex | 0.99 | 0.99 |
| bf16 varlen | 0.97 | 1.01 |

In fp32, logit error is 6e-6. Gradients (supplementary, not a requirement): fp32 error 3e-4.

The comparison script (`r7b.py`) is not part of this repository.

Activation remat and a training run on real weights are not verified.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/cohere2/`.
