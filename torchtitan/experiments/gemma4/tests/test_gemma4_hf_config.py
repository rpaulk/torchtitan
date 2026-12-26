# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model settings come from config.json."""

import json
from pathlib import Path

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.gemma4 import build_model_config

_E2B = Path(__file__).parent / "configs" / "gemma-4-E2B" / "config.json"


def test_settings_follow_config_json(tmp_path):
    hf = json.loads(_E2B.read_text())
    hf["text_config"].update(
        intermediate_size=512, sliding_window=64, rms_norm_eps=1e-5
    )
    hf["text_config"].update(initializer_range=0.05, pad_token_id=3)
    (tmp_path / "config.json").write_text(json.dumps(hf))

    config = build_model_config(
        "e2b",
        parallelism=ParallelismConfig(),
        seq_len=128,
        attn_backend="sdpa",
        hf_assets_path=str(tmp_path),
    )
    first = config.layers[0]
    assert first.feed_forward.w2.in_features == 512
    assert first.attention.inner_attention.sliding_window_size == 64
    assert first.attention.q_norm.eps == 1e-5
    assert config.tok_embeddings.padding_idx == 3
    init = config.tok_embeddings.param_init["weight"]
    assert init.keywords == {"std": 0.05, "pad_token_id": 3}
    assert first.attention.qkv.wq.param_init["weight"].keywords == {"std": 0.05}
