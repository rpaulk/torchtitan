# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Llama 4 flavors. Every model setting is read from the checkpoint's config.json.

``17B-16E`` is Scout and ``17B-128E`` is Maverick, base and Instruct alike. The
weights are under the Llama 4 Community License.
"""

import json
from dataclasses import fields
from functools import partial
from pathlib import Path
from typing import Any

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import VocabParallelEmbedding
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.attention import VarlenInnerAttention
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_gqa_config,
    make_moe_config,
    make_routed_experts_config,
    make_router_config,
    make_shared_expert_ffn_config,
)
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import LayerNorm, RMSNorm
from torchtitan.models.common.rope import (
    ComplexRoPE,
    ComplexVisionRoPE,
    Llama3ScalingConfig,
)
from torchtitan.models.gemma4.moe import Gemma4GroupedLinear, Gemma4RoutedExperts

from .model import (
    ChunkedFlexInnerAttention,
    ChunkedVarlenInnerAttention,
    Llama4Attention,
    Llama4Model,
    Llama4MoE,
    Llama4MultimodalModel,
    Llama4TransformerBlock,
)
from .vision import Llama4VisionAttention, Llama4VisionBlock, Llama4VisionEncoder

__all__ = ["MODEL_FLAVORS", "build_model_config"]

# Experts in each released size, to catch a flavor / checkpoint mix-up.
_NUM_EXPERTS = {"17B-16E": 16, "17B-128E": 128}
MODEL_FLAVORS = tuple(_NUM_EXPERTS)

# The released context lengths reach 10M tokens; the RoPE cache is sized by this.
_DEFAULT_MAX_SEQ_LEN = 262144


def _copy(cls: type, config: Any, **changes: Any) -> Any:
    """``config`` as the subclass ``cls``."""
    values = {f.name: getattr(config, f.name) for f in fields(config) if f.init}
    return cls(**(values | changes))


def _text_config(
    hf: dict[str, Any],
    *,
    attn_backend: str,
    seq_len: int,
    parallelism: ParallelismConfig,
    load_balance_loss_coeff: float | None,
) -> dict[str, Any]:
    """Arguments of ``Llama4Model.Config`` from a HF text config."""
    if hf["model_type"] != "llama4_text":
        raise ValueError(f"Not a llama4_text config: {hf['model_type']!r}")
    if hf["hidden_act"] != "silu":
        raise NotImplementedError(f"Llama 4 hidden_act {hf['hidden_act']!r}")
    for key in ("attention_dropout", "attention_bias", "router_jitter_noise"):
        if hf.get(key):
            raise NotImplementedError(f"Llama 4 {key} is not ported")
    if hf["num_experts_per_tok"] != 1:
        raise NotImplementedError("Llama 4 routes each token to one expert")

    rope = hf.get("rope_parameters") or {
        "rope_theta": hf["rope_theta"],
        **(hf.get("rope_scaling") or {}),
    }
    rope_type = rope.get("rope_type", "default")
    if rope_type == "llama3":
        scaling = Llama3ScalingConfig(
            factor=rope["factor"],
            low_freq_factor=rope["low_freq_factor"],
            high_freq_factor=rope["high_freq_factor"],
            original_max_position_embeddings=rope["original_max_position_embeddings"],
        )
    elif rope_type == "default":
        scaling = None
    else:
        raise NotImplementedError(f"Llama 4 rope_type {rope_type!r}")

    dim, head_dim = hf["hidden_size"], hf["head_dim"]
    n_heads, n_kv_heads = hf["num_attention_heads"], hf["num_key_value_heads"]
    n_layers, vocab = hf["num_hidden_layers"], hf["vocab_size"]
    num_experts = hf["num_local_experts"]
    std = hf.get("initializer_range", 0.02)
    normal = partial(nn.init.normal_, std=std)
    init = {"weight": normal}
    enable_sp = parallelism.enable_sequence_parallel
    enable_ep = parallelism.expert_parallel_degree > 1

    # As Llama4TextConfig.__post_init__ when the lists are not saved.
    interval = hf.get("no_rope_layer_interval", 4)
    use_rope = hf.get("no_rope_layers") or [
        int((i + 1) % interval != 0) for i in range(n_layers)
    ]
    moe_layers = hf.get("moe_layers")
    if moe_layers is None:
        step = hf.get("interleave_moe_layer_step", 1)
        moe_layers = range(step - 1, n_layers, step)
    chunk = hf.get("attention_chunk_size", 8192)

    norm = RMSNorm.Config(
        normalized_shape=dim,
        eps=hf["rms_norm_eps"],
        param_init={"weight": nn.init.ones_},
        sharding_config=norm_sharding_config(enable_sp=enable_sp),
    )
    full = get_attention_config(attn_backend)
    if chunk is None:
        chunked = full
    elif isinstance(full, VarlenInnerAttention.Config):
        chunked = ChunkedVarlenInnerAttention.Config(chunk_size=chunk)
    else:
        chunked = ChunkedFlexInnerAttention.Config(
            chunk_size=chunk,
            block_size=full.block_size,
            kernel_options=full.kernel_options,
        )
    rope_config = ComplexRoPE.Config(
        dim=head_dim,
        max_context_length=seq_len,
        theta=rope["rope_theta"],
        scaling=scaling,
    )

    # RoPE layers are the chunked ones: HF builds ``layer_types`` this way.
    layer_types = hf.get("layer_types") or [
        "chunked_attention" if rotate and chunk is not None else "full_attention"
        for rotate in use_rope
    ]
    inner = {"chunked_attention": chunked, "full_attention": full}

    def attention(layer: int) -> Llama4Attention.Config:
        rotate = bool(use_rope[layer])
        base = make_gqa_config(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            wqkv_param_init=init,
            wo_param_init=init,
            inner_attention=inner[layer_types[layer]],
            rope=rope_config if rotate else None,
            enable_sp=enable_sp,
        )
        return _copy(
            Llama4Attention.Config,
            base,
            qk_norm_eps=hf["rms_norm_eps"] if hf.get("use_qk_norm", True) else None,
            attn_temperature_tuning=hf.get("attn_temperature_tuning", True),
            floor_scale=hf.get("floor_scale", 8192),
            attn_scale=hf.get("attn_scale", 0.1),
        )

    def moe() -> Llama4MoE.Config:
        experts = make_routed_experts_config(
            dim=dim,
            hidden_dim=hf["intermediate_size"],
            num_experts=num_experts,
            top_k=1,
            param_init={name: normal for name in ("w1_EFD", "w2_EDF", "w3_EFD")},
            enable_ep=enable_ep,
        )
        # HF computes in the activations' dtype; the stock GroupedLinear casts to bf16.
        experts = _copy(
            Gemma4RoutedExperts.Config,
            experts,
            w13=_copy(Gemma4GroupedLinear.Config, experts.w13),
            w2=_copy(Gemma4GroupedLinear.Config, experts.w2),
        )
        base = make_moe_config(
            num_experts=num_experts,
            router=make_router_config(
                dim=dim,
                num_experts=num_experts,
                gate_param_init=init,
                score_func=Sigmoid.Config(),
            ),
            routed_experts=experts,
            shared_experts=make_shared_expert_ffn_config(
                dim=dim,
                hidden_dim=hf["intermediate_size"],
                w13_param_init=init,
                w2_param_init=init,
                enable_sp=enable_sp,
            ),
            aux_loss_coeff=load_balance_loss_coeff,
            enable_sp=enable_sp,
        )
        return _copy(Llama4MoE.Config, base)

    def dense():
        return make_ffn_config(
            dim=dim,
            hidden_dim=hf["intermediate_size_mlp"],
            w13_param_init=init,
            w2_param_init=init,
            enable_sp=enable_sp,
        )

    pad = hf.get("pad_token_id")

    def embedding_init(weight):
        normal(weight)
        if pad is not None:
            weight.data[pad].zero_()

    return dict(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=vocab,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab,
            embedding_dim=dim,
            padding_idx=pad,
            param_init={"weight": embedding_init},
            sharding_config=token_embedding_sharding_config(enable_sp=enable_sp),
        ),
        norm=norm,
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab,
            param_init=init,
            sharding_config=lm_head_sharding_config(),
        ),
        layers=[
            Llama4TransformerBlock.Config(
                attention=attention(i),
                attention_norm=norm,
                ffn_norm=norm,
                feed_forward=moe() if i in moe_layers else dense(),
            )
            for i in range(n_layers)
        ],
    )


def _vision_config(hf: dict[str, Any], *, text_dim: int) -> Llama4VisionEncoder.Config:
    if hf["model_type"] != "llama4_vision_model" or hf["hidden_act"] != "gelu":
        raise NotImplementedError("Unknown Llama 4 vision config")
    if hf.get("multi_modal_projector_bias") or hf.get("attention_dropout"):
        raise NotImplementedError("Unknown Llama 4 vision config")
    if hf.get("projector_dropout"):
        raise NotImplementedError("Llama 4 projector_dropout is not ported")
    dim, n_heads = hf["hidden_size"], hf["num_attention_heads"]
    image_size, patch = hf["image_size"], hf["patch_size"]
    ratio = hf["pixel_shuffle_ratio"]
    theta = (hf.get("rope_parameters") or hf)["rope_theta"]
    normal = partial(nn.init.normal_, std=hf.get("initializer_range", 0.02))
    scale = partial(nn.init.normal_, std=dim**-0.5)

    def linear(n_in: int, n_out: int, bias: bool = False) -> Linear.Config:
        param_init = {"weight": normal}
        if bias:
            param_init["bias"] = nn.init.zeros_
        return Linear.Config(
            in_features=n_in, out_features=n_out, bias=bias, param_init=param_init
        )

    def layer_norm() -> LayerNorm.Config:
        return LayerNorm.Config(
            normalized_shape=dim,
            eps=hf["norm_eps"],
            param_init={"weight": nn.init.ones_, "bias": nn.init.zeros_},
        )

    attention = Llama4VisionAttention.Config(
        n_heads=n_heads,
        wq=linear(dim, dim, bias=True),
        wk=linear(dim, dim, bias=True),
        wv=linear(dim, dim, bias=True),
        wo=linear(dim, dim, bias=True),
        rope=ComplexVisionRoPE.Config(
            dim=dim // n_heads,
            max_context_length=image_size // patch + 1,
            theta=theta,
            pair_layout="concatenated",
        ),
    )
    projector_in = hf["projector_input_dim"]
    projector_out = hf["projector_output_dim"]
    return Llama4VisionEncoder.Config(
        dim=dim,
        image_size=image_size,
        patch_size=patch,
        pixel_shuffle_ratio=ratio,
        param_init={"class_embedding": scale, "positional_embedding": scale},
        patch_embedding=linear(hf["num_channels"] * patch**2, dim),
        pre_norm=layer_norm(),
        layers=[
            Llama4VisionBlock.Config(
                attention=attention,
                fc1=linear(dim, hf["intermediate_size"], bias=True),
                fc2=linear(hf["intermediate_size"], dim, bias=True),
                attention_norm=layer_norm(),
                ffn_norm=layer_norm(),
            )
            for _ in range(hf["num_hidden_layers"])
        ],
        post_norm=layer_norm(),
        adapter_fc1=linear(hf["intermediate_size"], projector_in),
        adapter_fc2=linear(projector_out, projector_out),
        projector=linear(hf["vision_output_dim"], text_dim),
    )


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
    enable_vision: bool = False,
    load_balance_loss_coeff: float | None = None,
) -> Llama4Model.Config:
    """Settings come from ``hf_assets_path``/config.json.

    ``enable_vision`` builds ``Llama4MultimodalModel``. ``load_balance_loss_coeff``
    adds a router load-balancing loss, for training from random weights.
    ``seq_len`` defaults to ``max_position_embeddings``, at most 262144.
    """
    if flavor not in _NUM_EXPERTS:
        raise ValueError(f"Unknown Llama 4 flavor {flavor}: {MODEL_FLAVORS}")
    if hf_assets_path is None:
        raise ValueError(
            f"Llama 4 {flavor} reads its settings from config.json: "
            "pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "config.json") as f:
        config = json.load(f)
    hf = config["text_config"]
    if hf["num_local_experts"] != _NUM_EXPERTS[flavor]:
        raise ValueError(
            f"{hf_assets_path} has {hf['num_local_experts']} experts, not Llama 4 "
            f"{flavor}'s {_NUM_EXPERTS[flavor]}"
        )
    text = _text_config(
        hf,
        attn_backend=attn_backend,
        seq_len=seq_len or min(hf["max_position_embeddings"], _DEFAULT_MAX_SEQ_LEN),
        parallelism=parallelism,
        load_balance_loss_coeff=load_balance_loss_coeff,
    )
    if not enable_vision:
        return Llama4Model.Config(**text)
    return Llama4MultimodalModel.Config(
        **text,
        vision_encoder=_vision_config(config["vision_config"], text_dim=text["dim"]),
        image_token_id=config["image_token_index"],
    )
