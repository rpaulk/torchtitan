# Decision model on Gemma 4 26B-A4B-it

A typed-decision (Jev-style) model: it answers `noul` (yes/no), `score` (0-5) and
`choice` (2-16 options) questions about a state with one probability per option
from a single forward pass. It reuses `torchtitan/models/gemma4`, with
FlexAttention on every layer.

Two readouts:

- `letter`: the stock model; the answer letter is read from `lm_head`.
- `slots`: `lm_head` is replaced by a 24-output fp32 head, the layout of
  `autotrust/GEV-26B-Decide`, whose PEFT adapter and head load into this model.

## Run

```bash
python scripts/download_hf_assets.py --repo_id google/gemma-4-26B-A4B-it \
  --assets tokenizer safetensors config
python -m torchtitan_recipes.decision.gemma4.prepare_data

# {full, lora} x {letter, slots}; written for 8 GPUs.
NGPU=8 MODULE=torchtitan_recipes.models.decision_gemma4 \
  CONFIG=decision_gemma4_26b_lora_slots ./run_train.sh --output-dir outputs/lora_slots

# LoRA step checkpoint to a PEFT adapter and head.
python -m torchtitan_recipes.decision.gemma4.adapter_io \
  --checkpoint outputs/lora_slots/checkpoint/step-150 --out outputs/lora_slots/peft

python -m torchtitan_recipes.decision.gemma4.evaluate --readout slots \
  --weights ./assets/hf/gemma-4-26B-A4B-it --adapter outputs/lora_slots/peft/adapter \
  --head-file outputs/lora_slots/peft/head.safetensors
# A full fine-tune: --weights <output-dir>/checkpoint/exports/step-150, no adapter.

# Logits against HF+PEFT, and FlexAttention against SDPA gradients (needs peft).
python -m torchtitan_recipes.decision.gemma4.check_parity --dtype float32 \
  --adapter outputs/lora_slots/peft/adapter \
  --head-file outputs/lora_slots/peft/head.safetensors
```

## Parallelism

Verified: FSDP, `{full, LoRA} x {letter, slots}` training on 4 GPUs. The slots
head raises with tensor parallelism. Other parallelisms are not verified.

## Results

150 steps on 4 MI355X GPUs (4096 tokens per GPU per step), 2,094 held-out
questions, one temperature per kind fitted on `calib.jsonl`. One seed per row.

| Model | Accuracy | Brier | ECE | ECE at T=1 | NLL | Score MAE |
|---|---|---|---|---|---|---|
| Base `-it`, letter (no training) | 0.558 | 0.538 | 0.043 | 0.292 | 1.136 | 1.40 |
| Released GEV adapter, slots | 0.816 | 0.220 | 0.019 | 0.049 | 0.448 | 1.33 |
| LoRA, letter | 0.833 | 0.208 | 0.009 | 0.014 | 0.412 | 0.96 |
| LoRA, slots | 0.828 | 0.219 | 0.014 | 0.024 | 0.446 | 1.08 |
| Full, letter | 0.847 | 0.198 | 0.017 | 0.024 | 0.391 | 0.88 |
| Full, slots | 0.840 | 0.203 | 0.011 | 0.018 | 0.403 | 0.94 |

GEV was trained on other data, so its row is not a like-for-like comparison.
`score` (toxicity from `civil_comments`) is the weak kind: accuracy 0.39 at best.

## Parity with HF+PEFT

26B-A4B-it real weights on one GPU. 49 rows, up to 2,010 tokens, largest logit difference over the active slots:

| Adapter | Precision | Flex vs HF | SDPA vs HF | HF vs HF (merged, unmerged) | Gradients (supplementary, not a requirement), Flex vs SDPA |
|---|---|---|---|---|---|
| LoRA slots (ours) | fp32 | 0.0014 | 0.012 | 0.0012 | 1.5e-5 relative |
| LoRA slots (ours) | bf16 | 0.34 | 0.39 | 0.43 | 1.09 relative |
| Released GEV | fp32 | 0.155 | 0.155 | 0.0006 | 6.3e-3 relative |
| Released GEV | bf16 | 1.96 | 2.64 | 2.18 | 0.34 relative |

bf16 logits and gradients of this model are sensitive to the order of
operations, so compare in fp32.

Open: with the released GEV adapter in fp32, one 58-token `noul` row differs from
HF by 0.11 under both attention backends (the next worst row is 0.001 or less),
and no option choice changes. The cause is not established.
