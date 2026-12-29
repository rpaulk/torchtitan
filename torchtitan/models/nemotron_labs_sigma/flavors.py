# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron-Labs-Sigma flavors. Every setting is read from config.json."""

import dataclasses
from functools import partial
from typing import Any

import torch
from torch import nn
from torch.distributed.tensor import distribute_tensor, DTensor

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.decoder_sharding import (
    replicated_state_sharding_config,
)
from torchtitan.models.common.rope import _yarn_inv_freq, YaRNScalingConfig
from torchtitan.models.nemotron_labs_diffusion.flavors import (
    backbone_spec,
    load_hf_config,
    make_layers_and_heads,
)

from .model import NemotronLabsSigmaModel, SigmaDiffusionWeights

__all__ = ["MODEL_FLAVORS", "build_model_config", "make_model_config"]

MODEL_FLAVORS = ("8B",)

# Not in config.json: the value of the reference's configuration class.
_INITIALIZER_RANGE = 0.02


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class RatioYaRNScalingConfig(YaRNScalingConfig):
    """YaRN that also applies a factor below 1.

    The checkpoint's factor is ``max_position_embeddings /
    original_max_position_embeddings`` (0.25), which compresses positions; the
    base class keeps the unscaled frequencies for factors up to 1.
    """

    def inv_freq(self, dim: int, theta: float) -> torch.Tensor:
        return _yarn_inv_freq(
            dim,
            theta,
            self.factor,
            self.beta_fast,
            self.beta_slow,
            self.original_seq_len,
            self.truncate,
        )


def make_model_config(
    attn_backend: str = "flex",
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    hf: dict[str, Any],
) -> NemotronLabsSigmaModel.Config:
    """Build from a parsed config.json."""
    if (
        hf["hidden_act"] != "silu"
        or hf["tie_word_embeddings"]
        or hf["schedule_parameterization"] != "projected_bernstein"
        or not hf["replaid_clean_ar_embedding"]
    ):
        raise ValueError("Unsupported Sigma config")
    original = hf["rope_parameters"]["original_max_position_embeddings"]
    spec = backbone_spec(hf, yarn_factor=hf["max_position_embeddings"] / original)
    yarn = spec["yarn"]
    spec["yarn"] = RatioYaRNScalingConfig(
        **{f.name: getattr(yarn, f.name) for f in dataclasses.fields(yarn)}
    )
    spec["initializer_range"] = _INITIALIZER_RANGE
    degree = hf["schedule_degree"]
    diffusion = SigmaDiffusionWeights.Config(
        vocab_size=hf["vocab_size"],
        dim=hf["hidden_size"],
        embed_dim=hf["embed_dim"],
        schedule_degree=degree,
        self_condition=hf["replaid_selfcond"],
        param_init={
            "embedding": nn.init.normal_,
            "input_proj": nn.init.zeros_,
            "gamma_proj": nn.init.zeros_,
            "increments": partial(nn.init.constant_, val=1.0 / degree),
            "endpoints": _init_endpoints,
            **({"selfcond_proj": nn.init.zeros_} if hf["replaid_selfcond"] else {}),
        },
        # The checkpoint stores some of these in float32, and they are used in
        # float32.
        preserve_dtype_params=("embedding", "increments", "endpoints"),
    )
    diffusion.sharding_config = replicated_state_sharding_config(*diffusion.param_init)
    return NemotronLabsSigmaModel.Config(
        diffusion=diffusion,
        diffusion_block_size=hf["block_size"],
        time_conditioning=not hf["replaid_disable_time_conditioning"],
        output_prior=not hf["replaid_disable_output_prior"],
        **make_layers_and_heads(
            attn_backend,
            objective="diffusion",
            seq_len=seq_len,
            parallelism=parallelism,
            **spec,
        ),
    )


def _init_endpoints(param: torch.Tensor) -> None:
    """``gamma_0 = -3``, ``gamma_1 = 6``."""
    with torch.no_grad():
        values = torch.tensor([-3.0, 6.0], device=param.device, dtype=param.dtype)
        if isinstance(param, DTensor):
            # FSDP shards the two entries over ranks before initialization.
            values = distribute_tensor(values, param.device_mesh, param.placements)
        param.copy_(values)


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> NemotronLabsSigmaModel.Config:
    """Settings come from ``hf_assets_path``/config.json."""
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Nemotron-Labs-Sigma flavor {flavor}")
    hf = load_hf_config(hf_assets_path)
    max_len = hf["max_position_embeddings"]
    if seq_len is not None and seq_len > max_len:
        raise ValueError(f"Requested seq_len {seq_len} exceeds {max_len}")
    return make_model_config(
        attn_backend,
        seq_len=seq_len or max_len,
        parallelism=parallelism,
        hf=hf,
    )
