# AFM

Arcee AFM (`4.5B`). Settings are read from the checkpoint's `config.json`.

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Verified (real weights, one GPU) |
| FSDP / HSDP | Not verified on GPUs (placement checked on a 4-rank fake group) |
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

AFM-4.5B-Base, ours bf16 and fp32 vs HF bf16 and fp32, 512 and 6144 tokens,
FlexAttention and varlen:

- bf16: PASS. Logits, ours / HF bf16: flex 0.0155 / 0.0160 (512) and
  0.0149 / 0.0149 (6144), varlen 0.0181 / 0.0160 (512) and 0.0150 / 0.0147 (6144).
- fp32 FlexAttention, 512 tokens: ours matches HF (logits 4e-6).

Gradients (supplementary, not a requirement), bf16, ours / HF bf16: flex
0.130 / 0.165 (512) and 0.359 / 0.321 (6144), varlen 0.142 / 0.165 (512) and
0.325 / 0.396 (6144); fp32 flex 2e-5.

The comparison script (`afm_parity.py`) is not part of this repository.

No training run has been made.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/afm/`.

Arcee Trinity, the MoE successor, is a variant in this folder:
[TRINITY.md](./TRINITY.md).
