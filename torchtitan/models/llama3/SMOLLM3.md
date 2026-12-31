# SmolLM3

Hugging Face SmolLM3 (`3B`).

## Parallelism

Verified with real weights in the continued-pretraining recipe on C4, AMD
MI355X: 30 deterministic steps whose loss curve matches the same run under
another parallelism. SP, CP, TP and HSDP were compared against FSDP on 4 GPUs.

| Parallelism | Status |
|---|---|
| Single device | Verified |
| FSDP | Verified on 8 GPUs (against 1 GPU) |
| HSDP | Verified, 2 replicas x 2 shards |
| Tensor (TP) | Verified, TP 2 x FSDP 4 |
| Sequence (SP) | Verified with TP 2 |
| Context (CP) | Verified, CP 2 x FSDP 4, `AllGatherKVFlexInnerAttention` |
| Pipeline (PP) | Not supported: the released weights are tied, and PP rejects weight tying |

## HF numerics check

Compared: logits and gradients of the same checkpoint and input (512 tokens)
against HF in fp32, as relative L2 error. A bf16 run passes when our error is at
most 1.5x HF bf16's own. `SmolLM3-3B-Base`:

| Ours | Logits | Gradients |
|---|---|---|
| fp32, FlexAttention | 1.3e-6 | 6.1e-6 |
| bf16, FlexAttention | 0.0074 (HF bf16 0.0084) | 0.116 (HF bf16 0.154) |
| bf16, varlen | 0.0073 (HF bf16 0.0084) | 0.116 (HF bf16 0.154) |

`SmolLM3-3B` passes too (fp32 logits 2.0e-6, bf16 0.0082 against HF bf16
0.0085). The comparison script is not part of this repository.

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/llama3/test_smollm3.py`.
