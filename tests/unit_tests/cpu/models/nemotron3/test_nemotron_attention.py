# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native GQA attention vs the HF reference (fp32, CPU)."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from torchtitan.models.nemotron3.attention import NemotronAttention  # noqa: E402


@pytest.mark.parametrize("seq_len", [1, 9, 64])
def test_attention_matches_hf_fp32(seq_len):
    from transformers import NemotronHConfig
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHAttention

    cfg = NemotronHConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layers_block_type=["full_attention"],
        num_hidden_layers=1,
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    hf = NemotronHAttention(cfg, 0).float().eval()
    native = NemotronAttention(
        hidden_size=cfg.hidden_size,
        num_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
    ).float()
    native.load_state_dict(hf.state_dict(), strict=True)
    native.eval()

    torch.manual_seed(1)
    x = torch.randn(2, seq_len, cfg.hidden_size)
    with torch.no_grad():
        ref = hf(x)[0]
        out = native(x)
    assert torch.equal(out, ref)
