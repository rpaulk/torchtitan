# Dense Nemotron (`nemotron.py`): Luciole 1B and 23B

HF `NemotronForCausalLM` (`model_type: nemotron`). Settings come from the
checkpoint's `config.json`. Recipes:
`torchtitan_recipes/models/europe.py` (`luciole_*`). Luciole 8B is a hybrid and
is the `luciole_8b` flavor of `nemotron3`. Llama-Nemotron (`nemotron-nas`) is a
different architecture and is not ported.

## Parallelism

| Parallelism | Status |
|---|---|
| Single device | Numerics check below |
| FSDP / HSDP, SP, PP | Not verified |
| Tensor / Context / Expert | Rejected (`NotImplementedError`) |

## HF numerics check

Released weights, one GPU, VarlenAttention, relative L2 of the logits against HF
fp32 (512 tokens for instruct, 2048 for base).

| Checkpoint | ours bf16 | HF bf16 |
|---|---|---|
| Luciole 1B base | 0.0130 | 0.0133 |
| Luciole 1B instruct | 0.0225 | 0.0236 |
| Luciole 23B base | 0.0133 | 0.0142 |
| Luciole 23B instruct | 0.0250 | 0.0284 |
| Luciole 8B base (`nemotron3`) | 0.0079 | 0.0080 |
| Luciole 8B instruct (`nemotron3`) | 0.0134 | 0.0136 |

Tests (tiny random HF model):
`tests/unit_tests/cpu/models/llama3/test_nemotron.py`.
