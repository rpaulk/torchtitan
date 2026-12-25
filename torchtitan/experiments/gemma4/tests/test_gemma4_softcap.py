# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The trainer's chunked loss skips the model head and calls lm_head directly.

Guards against that path dropping Gemma 4's final logit soft-capping.
"""

import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.gemma4 import build_model_config


def test_lm_head_path_applies_softcapping():
    torch.manual_seed(0)
    cfg = build_model_config(
        "debugmodel", parallelism=ParallelismConfig(), attn_backend="sdpa", seq_len=32
    )
    model = cfg.build()
    model.init_states(buffer_device=torch.device("cpu"))
    with torch.no_grad():
        # Large head weights so uncapped logits clearly exceed the cap.
        model.lm_head.weight.mul_(200.0)
        tokens = torch.arange(1, 17)
        full = model(tokens)
        model._skip_lm_head = True
        chunked = model.lm_head(model(tokens))
    torch.testing.assert_close(chunked.reshape_as(full), full)
    assert chunked.abs().max() <= cfg.lm_head.softcapping
