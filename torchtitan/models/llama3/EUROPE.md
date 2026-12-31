# EuroLLM, Salamandra / ALIA, Teuken (`hf_config`)

These are plain `LlamaForCausalLM` checkpoints without biases. The `hf_config`
flavor of `llama3` sizes the model from the checkpoint's `config.json`
(`build_model_config("hf_config", ..., hf_assets_path=...)`). Recipes for
EuroLLM, Salamandra, ALIA and Luciole are in
`torchtitan_recipes/models/europe.py`, as `<name>_{pretrain,cpt,sft,lora}`
(Luciole's `sft` and `lora` are `<name>_instruct_*`). Teuken has no recipe: its
release has no `tokenizer.json`.

## Parallelism

The flavor builds the same sharding as the other Llama 3 flavors (see
[README.md](./README.md)); none was verified on these checkpoints. The numerics
check ran on one GPU.

## HF numerics check

Released weights, one GPU, relative L2 of the logits against HF fp32, bf16, with
VarlenAttention at 512 or 2048 tokens. A run passes when our error is at most
1.5x HF bf16's own.

| Checkpoint | ours bf16 | HF bf16 |
|---|---|---|
| EuroLLM 1.7B | 0.0098 | 0.0102 |
| EuroLLM 9B | 0.0059 | 0.0072 |
| EuroLLM 22B | 0.0056 | 0.0055 |
| Salamandra 2B | 0.0102 | 0.0118 |
| Salamandra 7B | 0.0120 | 0.0187 |
| Salamandra 7B instruct | 0.0110 | 0.0128 |
| Teuken 7B instruct (FlexAttention) | 0.0104 | 0.0123 |

Gradients are supplementary and not a requirement; some were above HF bf16's
(EuroLLM 9B 0.129 vs 0.085, 22B 0.108 vs 0.052, at 2048 tokens).

Not verified: ALIA 40B, other sizes and instruct releases.

Tests: `tests/unit_tests/cpu/models/llama3/test_hf_config_flavor.py`.
