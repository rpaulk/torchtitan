# Phi-4

Microsoft Phi-4 (`14B`) and Phi-4-mini (`mini`, partial LongRoPE).

## Parallelism

Run with real weights in the continued-pretraining setup on C4, AMD MI355X,
seq 4096, 30 deterministic steps, both sizes unless noted. HSDP, TP, TP+SP and
CP were compared against FSDP on 4 GPUs (step 30 loss within 1e-3).

| Parallelism | Status |
|---|---|
| Single device | Verified |
| FSDP | Verified on 8 GPUs (the data order differs from 1 GPU, so only the curve level compares) |
| HSDP | Verified, 2 replicas x 2 shards |
| Tensor (TP) | Verified, TP 2 x FSDP 4 |
| Sequence (SP) | Verified with TP 2 |
| Context (CP) | Verified, CP 2 x FSDP 4; rejected (`ValueError`) past the LongRoPE original length |
| Pipeline (PP) | 14B: runs, PP 2 x FSDP 4 at seq 2048, not compared numerically. mini: not supported, its weights are tied and PP rejects weight tying |

## HF numerics check

Real weights, one batch of random token ids, as relative L2 error against HF in
fp32. A bf16 run passes when our error is at most 1.5x HF bf16's own, for both
logits and gradients. All PASS.

| Run (ours) | Logits ours / HF bf16 | Gradients ours / HF bf16 |
|---|---|---|
| 14B flex bf16, 512 tokens | 0.0079 / 0.0088 | 0.018 / 0.017 |
| 14B varlen bf16, 512 | 0.0080 / 0.0088 | 0.019 / 0.017 |
| 14B flex fp32, 512 | 2.5e-6 | 4.7e-6 |
| mini flex bf16, 512 | 0.0063 / 0.0061 | 0.069 / 0.072 |
| mini varlen bf16, 512 | 0.0063 / 0.0061 | 0.069 / 0.072 |
| mini flex bf16, 6000 | 0.0049 / 0.0057 | 0.076 / 0.073 |
| mini flex fp32, 512 and 6000 | 1.2e-6, 1.6e-6 | 3.4e-6, 2.2e-5 |

Unit tests (tiny random HF models): `tests/unit_tests/cpu/models/llama3/test_phi4.py`.
