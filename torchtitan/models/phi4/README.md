# Phi-4

Microsoft Phi-4 (`14B`) and Phi-4-mini (`mini`, partial LongRoPE).

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Verified (real weights, one GPU) |
| FSDP / HSDP | Run on a single rank only (14B recipes); multi-GPU not verified |
| Tensor (TP) | Declared, not verified |
| Sequence (SP) | Declared, not verified |
| Context (CP) | Declared, not verified; rejected (`ValueError`) past the LongRoPE original length |
| Pipeline (PP) | Not verified |

"Declared" means the shared sharding constructors set placements for it;
it has not been run.

## HF numerics check

Compared: logits of the same checkpoint and input against HF in fp32 and bf16,
as relative L2 error. A bf16 run passes when our error against HF fp32 is at
most 1.5x HF bf16's own.

Real weights, ours vs HF bf16 and fp32, FlexAttention and varlen.

- 14B, bf16, 512 tokens: PASS (logits and gradients), logit numbers not recorded.
- mini, bf16, 6000 tokens: PASS (logits and gradients), logit numbers not recorded.
- mini, bf16, 512 tokens: varlen PASS (logits and gradients), logit numbers not recorded;
  flex: logits not recorded for this case.

Gradients (supplementary, not a requirement), ours flex / varlen (HF bf16):
14B 0.018 / 0.019 (0.017); mini 6000 tokens 0.054 / 0.053 (0.049); mini 512
tokens 1.07 / 0.20 (0.54). In fp32 the mini 512-token flex input has gradient
error 0.0008.

The comparison script (`smol_phi_parity.py`, `flavors/parity.py`) is not part of this repository.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/phi4/`.
