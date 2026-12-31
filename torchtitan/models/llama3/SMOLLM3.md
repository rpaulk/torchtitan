# SmolLM3

Hugging Face SmolLM3 (`3B`).

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Verified (real weights, one GPU) |
| FSDP / HSDP | Run on a single rank only (recipes); multi-GPU not verified |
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

Real weights, ours bf16 vs HF bf16 and fp32, 512 tokens, FlexAttention / varlen:
PASS. Logits 0.0074 / 0.0073 (HF bf16 0.0084).
Gradients (supplementary, not a requirement): 0.117 / 0.116 (HF bf16 0.154).

The comparison script (`smol_phi_parity.py`) is not part of this repository.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/llama3/test_smollm3.py`.
