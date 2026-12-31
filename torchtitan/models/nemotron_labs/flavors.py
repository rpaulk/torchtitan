# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron-Labs flavors: ``diffusion-8B`` and ``sigma-8B``.

Every setting is read from config.json.
"""

import dataclasses
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn
from torch.distributed.tensor import distribute_tensor, DTensor

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import (
    ComplexRoPE,
    Linear,
    RMSNorm,
    VocabParallelEmbedding,
)
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_gqa_config,
)
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    replicated_state_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.param_init import depth_scaled_std
from torchtitan.models.common.rope import yarn_inv_freq, YaRNScalingConfig
from torchtitan.models.llama3.model import Llama3TransformerBlock

from .model import (
    DualStreamFlexInnerAttention,
    NemotronLabsAttention,
    NemotronLabsDiffusionModel,
)
from .sigma import NemotronLabsSigmaModel, SigmaDiffusionWeights

__all__ = [
    "MODEL_FLAVORS",
    "build_model_config",
    "make_model_config",
    "make_sigma_model_config",
]

MODEL_FLAVORS = ("diffusion-8B", "sigma-8B")

Objective = Literal["ar", "diffusion"]
"""``diffusion``: the two-stream training mask. ``ar``: a plain causal decoder."""


def make_layers_and_heads(
    attn_backend: str,
    *,
    objective: Objective,
    seq_len: int,
    parallelism: ParallelismConfig,
    dim: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    hidden_dim: int,
    vocab_size: int,
    theta: float,
    yarn: YaRNScalingConfig,
    long_context_beta: float,
    norm_eps: float,
    initializer_range: float,
    diffusion_block_size: int,
    pad_token_id: int | None,
) -> dict[str, Any]:
    """The Decoder.Config fields shared by the Nemotron-Labs models."""
    if objective == "diffusion":
        if attn_backend != "flex":
            raise ValueError("The diffusion objective needs attn_backend='flex'.")
        inner = DualStreamFlexInnerAttention.Config(
            diffusion_block_size=diffusion_block_size
        )
    elif objective == "ar":
        inner = get_attention_config(attn_backend)
    else:
        raise ValueError(f"Unknown objective: {objective}")
    linear_init: dict[str, Callable] = {
        "weight": partial(nn.init.trunc_normal_, std=initializer_range)
    }
    enable_sp = parallelism.enable_sequence_parallel
    norm = RMSNorm.Config(
        normalized_shape=dim,
        eps=norm_eps,
        param_init={"weight": nn.init.ones_},
        sharding_config=norm_sharding_config(enable_sp=enable_sp),
    )
    layers = []
    for i in range(n_layers):
        depth_init: dict[str, Callable] = {
            "weight": partial(
                nn.init.trunc_normal_, std=depth_scaled_std(initializer_range, i)
            )
        }
        gqa = make_gqa_config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            wqkv_param_init=linear_init,
            wo_param_init=depth_init,
            inner_attention=inner,
            # One extra position: the noisy stream is shifted one ahead.
            rope=ComplexRoPE.Config(
                dim=head_dim,
                max_context_length=seq_len + 1,
                theta=theta,
                scaling=yarn,
            ),
            enable_sp=enable_sp,
        )
        layers.append(
            Llama3TransformerBlock.Config(
                attention=NemotronLabsAttention.Config(
                    **{
                        f.name: getattr(gqa, f.name)
                        for f in dataclasses.fields(gqa)
                        if f.init
                    },
                    long_context_beta=long_context_beta,
                    original_seq_len=yarn.original_seq_len,
                ),
                attention_norm=norm,
                ffn_norm=norm,
                feed_forward=make_ffn_config(
                    dim=dim,
                    hidden_dim=hidden_dim,
                    w13_param_init=linear_init,
                    w2_param_init=depth_init,
                    enable_sp=enable_sp,
                ),
            )
        )
    return dict(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            padding_idx=pad_token_id,
            param_init={"weight": partial(nn.init.normal_, std=initializer_range)},
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm,
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=linear_init,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=layers,
    )


def load_hf_config(hf_assets_path: str | None) -> dict[str, Any]:
    """The checkpoint's config.json."""
    if hf_assets_path is None:
        raise ValueError(
            "Nemotron-Labs models read their settings from config.json: pass "
            "hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        return json.load(f)


def backbone_spec(hf: dict[str, Any], *, yarn_factor: float) -> dict[str, Any]:
    """make_layers_and_heads arguments that come from config.json."""
    rope = hf["rope_parameters"]
    if rope["rope_type"] != "yarn" or rope["mscale"] != rope["mscale_all_dim"]:
        raise ValueError(f"Unsupported rope_parameters: {rope}")
    return dict(
        dim=hf["hidden_size"],
        n_layers=hf["num_hidden_layers"],
        n_heads=hf["num_attention_heads"],
        n_kv_heads=hf["num_key_value_heads"],
        head_dim=hf["head_dim"],
        hidden_dim=hf["intermediate_size"],
        vocab_size=hf["vocab_size"],
        theta=rope["rope_theta"],
        yarn=YaRNScalingConfig(
            factor=yarn_factor,
            beta_fast=rope["beta_fast"],
            beta_slow=rope["beta_slow"],
            original_seq_len=rope["original_max_position_embeddings"],
            truncate=rope.get("truncate", True),
        ),
        long_context_beta=rope["llama_4_scaling_beta"],
        norm_eps=hf["rms_norm_eps"],
        pad_token_id=hf.get("pad_token_id"),
        diffusion_block_size=hf["block_size"],
    )


def make_model_config(
    attn_backend: str = "flex",
    *,
    objective: Objective = "diffusion",
    seq_len: int,
    parallelism: ParallelismConfig,
    hf: dict[str, Any],
) -> NemotronLabsDiffusionModel.Config:
    """Build from a parsed config.json."""
    if hf["hidden_act"] != "silu" or hf["attention_bias"] or hf["mlp_bias"]:
        raise ValueError("Unsupported hidden_act or bias settings")
    if hf["sliding_window"] is not None or hf["tie_word_embeddings"]:
        raise ValueError("Unsupported sliding_window or tied embeddings")
    spec = backbone_spec(hf, yarn_factor=hf["rope_parameters"]["factor"])
    spec["initializer_range"] = hf["initializer_range"]
    return NemotronLabsDiffusionModel.Config(
        mask_token_id=hf["mask_token_id"],
        diffusion_block_size=hf["block_size"],
        **make_layers_and_heads(
            attn_backend,
            objective=objective,
            seq_len=seq_len,
            parallelism=parallelism,
            **spec,
        ),
    )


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
        return yarn_inv_freq(
            dim,
            theta,
            self.factor,
            self.beta_fast,
            self.beta_slow,
            self.original_seq_len,
            self.truncate,
        )


def make_sigma_model_config(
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
    # pyrefly: ignore [not-iterable]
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
    objective: Objective = "diffusion",
) -> NemotronLabsDiffusionModel.Config:
    """Settings come from ``hf_assets_path``/config.json.

    ``sigma-8B`` returns a ``NemotronLabsSigmaModel.Config``, which subclasses
    the diffusion one and has no ``ar`` objective.
    """
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Nemotron-Labs flavor {flavor}")
    if flavor == "sigma-8B" and objective != "diffusion":
        raise ValueError("sigma-8B only has the diffusion objective.")
    hf = load_hf_config(hf_assets_path)
    max_len = hf["max_position_embeddings"]
    if seq_len is not None and seq_len > max_len:
        raise ValueError(f"Requested seq_len {seq_len} exceeds {max_len}")
    if flavor == "sigma-8B":
        return make_sigma_model_config(
            attn_backend,
            seq_len=seq_len or max_len,
            parallelism=parallelism,
            hf=hf,
        )
    return make_model_config(
        attn_backend,
        objective=objective,
        seq_len=seq_len or max_len,
        parallelism=parallelism,
        hf=hf,
    )
