# Marin

Stanford Marin (`8B`, Llama architecture, `marin.py` here; `32B`, Qwen3
architecture, [`qwen3/marin.py`](../qwen3/marin.py)).

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Verified for 8B (real weights, one GPU) |
| FSDP / HSDP | Declared, not verified |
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

8B base and instruct, 1024 tokens, ours bf16 vs HF bf16 and fp32,
FlexAttention: PASS. Logits, ours / HF bf16: base 0.00245 / 0.00247, instruct
0.0089 / 0.0091.
Gradients (supplementary, not a requirement): 1.05x (base) and 0.96x (instruct)
HF bf16's error.

32B has no real-weight check; only the tiny-model tests cover it.

The comparison script (`wave_marin/parity.py`) is not part of this repository.

No training run has been made.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/llama3/test_marin.py`.
