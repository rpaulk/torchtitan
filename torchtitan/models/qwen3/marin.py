# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Stanford Marin 32B (base): the Qwen3 decoder (QK-Norm, head_dim 128) with
Llama 3 RoPE frequency scaling, which ``CosSinRoPE`` does not build.

Every model setting is read from the checkpoint's config.json.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import RMSNorm
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_gqa_config,
)
from torchtitan.models.common.decoder_sharding import norm_sharding_config
from torchtitan.models.common.rope import CosSinRoPE
from torchtitan.models.llama3.marin import decoder_fields, load_hf_config, rope_settings
from torchtitan.models.qwen3.model import Qwen3Model, Qwen3TransformerBlock

__all__ = ["MODEL_FLAVORS", "MarinRoPE", "build_model_config"]

_NORM_INIT: dict[str, Callable] = {"weight": nn.init.ones_}

MODEL_FLAVORS = ("32B",)


class MarinRoPE(CosSinRoPE):
    """``CosSinRoPE`` with any ``RoPE.Config.scaling`` of the frequencies."""

    @dataclass(kw_only=True, slots=True)
    class Config(CosSinRoPE.Config):
        pass

    def _precompute_cache(self) -> torch.Tensor:
        cfg = self.config
        inv_freq_F = cfg.inv_freq()
        positions_P = torch.arange(
            cfg.max_context_length, dtype=inv_freq_F.dtype, device=inv_freq_F.device
        )
        angles_PF = torch.outer(positions_P, inv_freq_F).float()
        angles_PD = torch.cat([angles_PF, angles_PF], dim=-1)
        return torch.cat([angles_PD.cos(), angles_PD.sin()], dim=-1)


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> Qwen3Model.Config:
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Marin flavor {flavor!r}: {MODEL_FLAVORS}")
    config = load_hf_config(flavor, hf_assets_path, model_type="qwen3")
    # The released max_position_embeddings (4096) is the training length. RoPE
    # reaches further, so a longer seq_len is allowed, as transformers allows it.
    context_len = seq_len or config["max_position_embeddings"]

    dim = config["hidden_size"]
    n_heads = config["num_attention_heads"]
    head_dim = config.get("head_dim") or dim // n_heads
    theta, scaling = rope_settings(config)
    enable_sp = parallelism.enable_sequence_parallel
    linear_init: dict[str, Callable] = {
        "weight": partial(nn.init.trunc_normal_, std=config["initializer_range"])
    }

    def norm(size: int, *, sharded: bool = True) -> RMSNorm.Config:
        return RMSNorm.Config(
            normalized_shape=size,
            eps=config["rms_norm_eps"],
            param_init=_NORM_INIT,
            sharding_config=(
                norm_sharding_config(enable_sp=enable_sp) if sharded else None
            ),
        )

    rope = MarinRoPE.Config(
        dim=head_dim, max_context_length=context_len, theta=theta, scaling=scaling
    )
    inner_attention = get_attention_config(attn_backend)
    layers = [
        Qwen3TransformerBlock.Config(
            attention_norm=norm(dim),
            ffn_norm=norm(dim),
            attention=make_gqa_config(
                dim=dim,
                n_heads=n_heads,
                n_kv_heads=config["num_key_value_heads"],
                head_dim=head_dim,
                wqkv_param_init=linear_init,
                wo_param_init=linear_init,
                inner_attention=inner_attention,
                rope=rope,
                qk_norm=norm(head_dim, sharded=False),
                enable_sp=enable_sp,
            ),
            feed_forward=make_ffn_config(
                dim=dim,
                hidden_dim=config["intermediate_size"],
                w13_param_init=linear_init,
                w2_param_init=linear_init,
                enable_sp=enable_sp,
            ),
        )
        for _ in range(config["num_hidden_layers"])
    ]
    return Qwen3Model.Config(
        # pyrefly: ignore [bad-argument-type]
        layers=layers,
        **decoder_fields(config, context_len=context_len, enable_sp=enable_sp),
    )
