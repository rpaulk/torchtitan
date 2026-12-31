# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral 3 text model: the Llama 3 decoder with a head_dim of its own.

Every model setting is read from the checkpoint's config.json.

"15B" is ServiceNow's Apriel 1.6 15B (text model): a Mistral Nemo 12B deepened to
48 layers and trained on, released as a ``llava`` checkpoint with a Pixtral tower.
"""

from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
from typing import Any

import torch.nn as nn
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import (
    ComplexRoPE,
    Linear,
    RMSNorm,
    VocabParallelEmbedding,
)
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.llama3.flavors import build_llama3_layers
from torchtitan.models.llama3.model import Llama3Model

from .mistral3_state_dict_adapter import Mistral3StateDictAdapter

__all__ = ["Mistral3Model", "MODEL_FLAVORS", "build_model_config"]


class Mistral3Model(Llama3Model):
    state_dict_adapter_cls = Mistral3StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Llama3Model.Config):
        dim: int = 5120
        vocab_size: int = 131072


_NORM_INIT = {"weight": nn.init.ones_}

MODEL_FLAVORS = ("24B", "15B")


def _load_text_config(flavor: str, hf_assets_path: str | None) -> dict[str, Any]:
    """The text model's settings in the checkpoint's config.json."""
    if hf_assets_path is None:
        raise ValueError(
            f"Mistral 3 {flavor} reads its settings from config.json: "
            "pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        config = json.load(f)
    # Text-only (model_type "mistral") checkpoints have no text_config.
    text = config.get("text_config", config)
    rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
    unsupported = {
        "rope_type": rope.get("rope_type", "default") != "default",
        "sliding_window": text.get("sliding_window") is not None,
        "hidden_act": text["hidden_act"] != "silu",
        "tie_word_embeddings": config.get("tie_word_embeddings", False)
        or text.get("tie_word_embeddings", False),
    }
    if bad := [name for name, is_bad in unsupported.items() if is_bad]:
        raise ValueError(f"Mistral 3 does not support these config.json values: {bad}")
    return text


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
    hf_assets_path: str | None = None,
) -> Mistral3Model.Config:
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Mistral 3 flavor {flavor!r}: {MODEL_FLAVORS}")
    text = _load_text_config(flavor, hf_assets_path)
    max_context_len = text["max_position_embeddings"]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )

    dim = text["hidden_size"]
    vocab_size = text["vocab_size"]
    head_dim = text["head_dim"]
    eps = text["rms_norm_eps"]
    # transformers 5 saves rope_theta inside rope_parameters.
    theta = text.get("rope_theta") or text["rope_parameters"]["rope_theta"]
    std = text["initializer_range"]
    enable_sp = parallelism.enable_sequence_parallel
    linear_init = {"weight": partial(nn.init.trunc_normal_, std=std)}
    return Mistral3Model.Config(
        max_context_length=context_len,
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init={"weight": partial(nn.init.normal_, std=std)},
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            eps=eps,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(enable_sp=enable_sp),
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=linear_init,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=build_llama3_layers(
            n_layers=text["num_hidden_layers"],
            dim=dim,
            n_heads=text["num_attention_heads"],
            n_kv_heads=text["num_key_value_heads"],
            head_dim=head_dim,
            hidden_dim=text["intermediate_size"],
            norm_eps=eps,
            rope=ComplexRoPE.Config(
                dim=head_dim, max_context_length=context_len, theta=theta
            ),
            attn_backend=attn_backend,
            enable_sp=enable_sp,
        ),
    )
