# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native norm and MLP blocks vs the HF reference (CPU)."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from torchtitan.models.nemotron3.layers import (  # noqa: E402
    NemotronMLP,
    NemotronRMSNorm,
)


def _hf_cfg():
    from transformers import NemotronHConfig

    return NemotronHConfig(
        hidden_size=64,
        intermediate_size=128,
        mlp_hidden_act="relu2",
        mlp_bias=False,
        layer_norm_epsilon=1e-5,
        layers_block_type=["mlp"],
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_matches_hf(dtype):
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHRMSNorm

    cfg = _hf_cfg()
    hf = NemotronHRMSNorm(cfg.hidden_size, eps=cfg.layer_norm_epsilon).to(dtype)
    with torch.no_grad():
        hf.weight.normal_(std=0.5, generator=torch.Generator().manual_seed(0))
    native = NemotronRMSNorm(cfg.hidden_size, eps=cfg.layer_norm_epsilon).to(dtype)
    native.load_state_dict(hf.state_dict(), strict=True)

    x = torch.randn(2, 9, cfg.hidden_size, generator=torch.Generator().manual_seed(1)).to(dtype)
    torch.testing.assert_close(native(x), hf(x), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mlp_matches_hf(dtype):
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMLP

    cfg = _hf_cfg()
    hf = NemotronHMLP(cfg).to(dtype).eval()
    native = NemotronMLP(cfg.hidden_size, cfg.intermediate_size).to(dtype).eval()
    native.load_state_dict(hf.state_dict(), strict=True)

    x = torch.randn(2, 9, cfg.hidden_size, generator=torch.Generator().manual_seed(2)).to(dtype)
    with torch.no_grad():
        torch.testing.assert_close(native(x), hf(x), rtol=0, atol=0)
