# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native MoE block vs the HF reference (fp32, CPU)."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from torchtitan.models.nemotron3.moe import NemotronMoE  # noqa: E402


@pytest.mark.parametrize("seq_len", [1, 7, 33])
def test_moe_matches_hf_fp32(seq_len):
    from transformers import NemotronHConfig
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

    cfg = NemotronHConfig(
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=48,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        mlp_hidden_act="relu2",
        mlp_bias=False,
        moe_latent_size=None,
        layers_block_type=["moe"],
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)
    hf = NemotronHMoE(cfg, 0).float().eval()
    with torch.no_grad():
        for p in hf.parameters():
            p.normal_(std=0.05)
        hf.gate.e_score_correction_bias.normal_(std=0.01)

    native = NemotronMoE(
        hidden_size=cfg.hidden_size,
        moe_intermediate_size=cfg.moe_intermediate_size,
        shared_intermediate_size=cfg.moe_shared_expert_intermediate_size,
        n_experts=cfg.n_routed_experts,
        top_k=cfg.num_experts_per_tok,
        n_group=cfg.n_group,
        topk_group=cfg.topk_group,
        routed_scaling_factor=cfg.routed_scaling_factor,
        norm_topk_prob=cfg.norm_topk_prob,
    ).float()
    native.load_state_dict(hf.state_dict(), strict=True)
    native.eval()

    torch.manual_seed(1)
    x = torch.randn(2, seq_len, cfg.hidden_size)
    with torch.no_grad():
        ref = hf(x)
        out = native(x)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)
