# Mistral 4

Mistral Small 4 text model (`small4_119b`, MoE). Vision is not ported.
Mistral Large 3 (675B) is the `large3` variant, described below.

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Covered by a GPU test on a tiny model |
| FSDP / HSDP | Verified (FSDP, real weights, 8 GPUs); HSDP not verified |
| Tensor (TP) | Rejected (`ValueError`) |
| Context (CP) | Rejected (`ValueError`) |
| Expert (EP) | Rejected (`ValueError`) |
| Sequence (SP) | Not verified |
| Pipeline (PP) | Not verified |

## HF numerics check

Compared: logits of the same checkpoint and input against HF in fp32 and bf16,
as relative L2 error. A bf16 run passes when our error against HF fp32 is at
most 1.5x HF bf16's own.

Mistral-Small-4-119B under 8-GPU FSDP, 512 tokens, FlexAttention, bf16 and fp32
vs HF bf16 and fp32: PASS.

| Run | Logit error | Gradients (supplementary, not a requirement) |
|---|---|---|
| ours bf16 vs HF fp32 | 0.135 | 0.637 |
| HF bf16 vs HF fp32 | 0.136 | 0.914 |
| ours fp32 vs HF fp32 | 4e-6 | 9e-5 |

Not verified: positions above 8192, SDPA on real weights, the trainer's default
precision.

The comparison script (`mistral4/compare.py`) is not part of this repository.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/mistral4/`, `tests/unit_tests/gpu/models/mistral4/`.

## Mistral Large 3 (`large3.py`)

Text model of the Base and Instruct releases (`large3_675b`), loaded from
Mistral's own format: `params.json` and the consolidated per-expert checkpoint,
with FP8 block scales dequantized on load. Exports are text only and unquantized,
in the released tensor names. Recipes:
`torchtitan_recipes/models/mistral_large3.py`.

| Parallelism | Status |
|---|---|
| Single device | Layer-streamed for the numerics check; the weights do not fit one device |
| FSDP | Full-weight bf16 training ran on 32 GPUs; no HF comparison under FSDP |
| float32 full-weight training | Failed at this size; the recipes use bfloat16 |
| Tensor / Context / Expert | Rejected (`ValueError`) |
| HSDP, SP, PP | Not verified |

Numerics: released weights, full depth (streamed layer by layer on one GPU),
512 tokens, FlexAttention, relative L2 of the logits against HF
`Mistral4ForCausalLM` (SDPA) in fp32.

| Checkpoint | ours bf16 | HF bf16 | ours fp32 |
|---|---|---|---|
| Instruct | 0.115 | 0.116 | 4.5e-6 |
| Base | 0.099 | 0.096 | 4.2e-3 |

Tests (tiny random HF models):
`tests/unit_tests/cpu/models/mistral4/test_mistral_large3.py`.
