# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DiffusionGemma flavors: the Gemma 4 layer stack plus the self-conditioning block.

The released size reads every setting from the checkpoint's config.json.
"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.decoder_sharding import norm_sharding_config
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.gemma4.flavors import (
    _create_gemma4_config,
    _FLAVOR_SPECS as _GEMMA4_SPECS,
)
from torchtitan.models.gemma4.model import Gemma4Attention, GLOBAL, SLIDING
from torchtitan.models.gemma4.multimodal import SLIDING_BIDIRECTIONAL
from torchtitan.models.gemma4.vision_encoder import Gemma4VisionEncoder
from .model import (
    check_parallelism,
    DiffusionGemmaAttention,
    DiffusionGemmaInnerAttention,
    DiffusionGemmaLMHead,
    DiffusionGemmaModel,
    SelfConditioning,
)

__all__ = ["MODEL_FLAVORS", "build_model_config", "load_hf_config"]

# Tiny model for CPU tests: MoE, K-as-V global layers, images.
_DEBUG = dict(
    spec=dict(_GEMMA4_SPECS["debugmodel_moe"]),
    canvas_length=12,
    encoders=dict(
        vision_encoder=Gemma4VisionEncoder.Config(
            dim=32,
            hidden_dim=48,
            n_layers=2,
            n_heads=2,
            head_dim=16,
            patch_size=4,
            position_embedding_size=64,
        ),
        vision_dim=32,
        image_token_id=2000,
    ),
)
_RELEASED_FLAVORS = ("26b_a4b",)
MODEL_FLAVORS = ("debugmodel", *_RELEASED_FLAVORS)


def load_hf_config(hf_assets_path: str | None) -> dict[str, Any]:
    """The checkpoint's config.json."""
    if hf_assets_path is None:
        raise ValueError(
            "DiffusionGemma reads its settings from config.json: pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        return json.load(f)


def _global_heads(text: dict[str, Any]) -> tuple[int, int]:
    """head_dim and KV heads of the full-attention layers. The release has ``global_*`` keys;
    a config re-saved by transformers has them per layer."""
    if "global_head_dim" in text:
        return text["global_head_dim"], text["num_global_key_value_heads"]
    per_layer = {int(k): v for k, v in text["per_layer_config"].items()}
    full = [i for i, t in enumerate(text["layer_types"]) if t == "full_attention"]
    found = {
        (per_layer[i]["head_dim"], per_layer[i]["num_key_value_heads"]) for i in full
    }
    if len(found) != 1:
        raise ValueError(f"full-attention layers differ in their heads: {found}")
    return found.pop()


def _released(hf: dict[str, Any]) -> dict[str, Any]:
    """Settings from a DiffusionGemma config.json."""
    text, vision = hf["text_config"], hf["vision_config"]
    kinds = {"full_attention": GLOBAL, "sliding_attention": SLIDING}
    rope = {kinds[k]: v for k, v in text["rope_parameters"].items()}
    global_head_dim, global_kv_heads = _global_heads(text)
    spec = dict(
        dim=text["hidden_size"],
        n_layers=text["num_hidden_layers"],
        n_heads=text["num_attention_heads"],
        n_kv_heads=text["num_key_value_heads"],
        hidden_dim=text["intermediate_size"],
        head_dim=text["head_dim"],
        global_head_dim=global_head_dim,
        global_kv_heads=global_kv_heads,
        attention_k_eq_v=True,  # HF: full-attention layers have no v_proj
        vocab_size=text["vocab_size"],
        sliding_window=text["sliding_window"],
        types=[kinds[t] for t in text["layer_types"]],
        theta={k: v["rope_theta"] for k, v in rope.items()},
        partial_rotary_factor={
            k: v.get("partial_rotary_factor", 1.0) for k, v in rope.items()
        },
        eps=text["rms_norm_eps"],
        initializer_range=text["initializer_range"],
        pad_token_id=text["pad_token_id"],
        num_experts=text["num_experts"],
        top_k=text["top_k_experts"],
        moe_hidden_dim=text["moe_intermediate_size"],
        final_logit_softcapping=text["final_logit_softcapping"],
    )
    eos = text["eos_token_id"]
    return dict(
        spec=spec,
        canvas_length=hf["canvas_length"],
        eos_token_id=eos[0] if isinstance(eos, list) else eos,
        max_context_length=text["max_position_embeddings"],
        encoders=dict(
            vision_encoder=Gemma4VisionEncoder.Config(
                dim=vision["hidden_size"],
                hidden_dim=vision["intermediate_size"],
                n_layers=vision["num_hidden_layers"],
                n_heads=vision["num_attention_heads"],
                head_dim=vision["head_dim"],
                use_clipped_linears=vision["use_clipped_linears"],
                standardize=vision["standardize"],
                patch_size=vision["patch_size"],
                position_embedding_size=vision["position_embedding_size"],
                pooling_kernel_size=vision["pooling_kernel_size"],
                rope_theta=vision["rope_parameters"]["rope_theta"],
                norm_eps=vision["rms_norm_eps"],
            ),
            vision_dim=vision["hidden_size"],
            image_token_id=hf["image_token_id"],
        ),
    )


def _field_values(config: Any) -> dict[str, Any]:
    return {f.name: getattr(config, f.name) for f in fields(config) if f.init}


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> DiffusionGemmaModel.Config:
    """``seq_len`` bounds the conversation; the canvas comes on top of it."""
    flavor = flavor.lower()
    check_parallelism(parallelism)
    if flavor in _RELEASED_FLAVORS:
        settings: dict[str, Any] = _released(load_hf_config(hf_assets_path))
    elif flavor == "debugmodel":
        settings = dict(_DEBUG, max_context_length=4096, eos_token_id=1)
    else:
        raise ValueError(f"unknown DiffusionGemma flavor {flavor!r}")
    canvas = settings["canvas_length"]
    context = seq_len or settings["max_context_length"]
    if context > settings["max_context_length"]:
        raise ValueError(f"seq_len {context} exceeds the model's context length")
    spec = settings["spec"]
    # The last canvas of a conversation and the collator's closing token sit past seq_len.
    text = _create_gemma4_config(
        **spec,
        attn_backend="sdpa",  # replaced below
        seq_len=context + canvas + 1,
        parallelism=parallelism,
    )
    window = spec.get("sliding_window", 1024)
    for i, layer in enumerate(text.layers):
        attention = layer.attention
        values = _field_values(attention)
        values["inner_attention"] = DiffusionGemmaInnerAttention.Config(
            # pyrefly: ignore [bad-argument-type]
            backend=attn_backend,
            # pyrefly: ignore [missing-attribute]
            window=window if attention.layer_type == SLIDING else None,
            sharding_config=attention.inner_attention.sharding_config,
        )
        assert isinstance(attention, Gemma4Attention.Config)
        layer.attention = DiffusionGemmaAttention.Config(**values, layer_idx=i)

    enable_sp = parallelism.enable_sequence_parallel
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)
    norm = text.layers[0].ffn_norm
    assert isinstance(norm, RMSNorm.Config)
    pre_norm = type(norm)(**_field_values(norm))
    post_norm = type(norm)(
        normalized_shape=text.dim,
        eps=norm.eps,
        elementwise_affine=False,
        sharding_config=norm_sharding,
    )
    mlp = text.layers[0].feed_forward
    assert isinstance(mlp, DenseFeedForward.Config)
    values = _field_values(text)
    values["max_context_length"] = context
    head = values["lm_head"]
    values["lm_head"] = DiffusionGemmaLMHead.Config(**_field_values(head))
    return DiffusionGemmaModel.Config(
        **values,
        **settings["encoders"],
        image_attention=SLIDING_BIDIRECTIONAL,  # unused: the encoder builds its own masks
        self_conditioning=SelfConditioning.Config(
            pre_norm=pre_norm, mlp=mlp, post_norm=post_norm
        ),
        canvas_length=canvas,
        eos_token_id=settings["eos_token_id"],
    )
