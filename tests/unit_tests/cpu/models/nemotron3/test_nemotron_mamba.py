# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native Mamba-2 mixer vs the HF reference (fp32, CPU)."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from torchtitan.models.nemotron3.mamba import NemotronMamba2Mixer  # noqa: E402


def _hf_mixer():
    from transformers import NemotronHConfig
    from transformers.models.nemotron_h.modeling_nemotron_h import (
        NemotronHMamba2Mixer,
    )

    cfg = NemotronHConfig(
        hidden_size=64,
        mamba_num_heads=4,
        mamba_head_dim=16,
        ssm_state_size=8,
        n_groups=2,
        conv_kernel=4,
        chunk_size=16,
        layer_norm_epsilon=1e-5,
        layers_block_type=["linear_attention"],
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    hf = NemotronHMamba2Mixer(cfg, 0).float().eval()
    with torch.no_grad():
        for p in hf.parameters():
            p.normal_(std=0.1)
    return cfg, hf


@pytest.mark.parametrize("seq_len", [5, 16, 40])
def test_mamba_mixer_matches_hf_bf16(seq_len):
    cfg, hf = _hf_mixer()
    hf = hf.to(torch.bfloat16)
    native = NemotronMamba2Mixer(
        hidden_size=cfg.hidden_size,
        num_heads=cfg.mamba_num_heads,
        head_dim=cfg.mamba_head_dim,
        state_size=cfg.ssm_state_size,
        n_groups=cfg.n_groups,
        conv_kernel=cfg.conv_kernel,
        chunk_size=cfg.chunk_size,
        eps=cfg.layer_norm_epsilon,
    ).to(torch.bfloat16)
    native.load_state_dict(hf.state_dict(), strict=True)
    native.eval()

    torch.manual_seed(1)
    x = torch.randn(1, seq_len, cfg.hidden_size).to(torch.bfloat16)
    with torch.no_grad():
        ref = hf(x)
        ref = ref[0] if isinstance(ref, tuple) else ref
        out = native(x)
    assert out.dtype == ref.dtype == torch.bfloat16
    assert torch.equal(out, ref)


@pytest.mark.parametrize("seq_len", [5, 16, 40])
def test_mamba_mixer_matches_hf_fp32(seq_len):
    cfg, hf = _hf_mixer()
    native = NemotronMamba2Mixer(
        hidden_size=cfg.hidden_size,
        num_heads=cfg.mamba_num_heads,
        head_dim=cfg.mamba_head_dim,
        state_size=cfg.ssm_state_size,
        n_groups=cfg.n_groups,
        conv_kernel=cfg.conv_kernel,
        chunk_size=cfg.chunk_size,
        eps=cfg.layer_norm_epsilon,
    ).float()
    native.load_state_dict(hf.state_dict(), strict=True)
    native.eval()

    torch.manual_seed(1)
    x = torch.randn(1, seq_len, cfg.hidden_size)
    with torch.no_grad():
        ref = hf(x)
        ref = ref[0] if isinstance(ref, tuple) else ref
        out = native(x)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
