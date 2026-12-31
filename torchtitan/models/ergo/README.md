# Ergo

Amazon Ergo (`55b`, the released `Amazon-FMR/Ergo-bf16`, about 1.1T parameters):
a mixture-of-experts model. Settings are read from the checkpoint's
`config.json`. Recipes: `torchtitan_recipes/models/ergo.py`.

## Not verified

There is no result on the real weights: no HF comparison, no load or export of
the released checkpoint, and no training run. Only tiny random HF models were
compared, on CPU (`tests/unit_tests/cpu/models/ergo/test_ergo.py`). The
checkpoint (2.2 TB in bfloat16) needs several GPU nodes, and full AdamW training
needs more GPU memory than 32 GPUs with 288 GB each leave comfortably (inferred
from the sizes, not measured).

## Parallelism

FSDP and expert parallelism are accepted; tensor, sequence and context
parallelism raise. None has been run on GPUs with the released model.
