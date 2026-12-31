# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral Large 3 text model: the Mistral 4 decoder in Mistral's own release format.

Transformers has no class for it. The text model is the computation of HF
``Mistral4ForCausalLM`` with dense first layers, YaRN RoPE without magnitude
correction and no YaRN factor on the softmax scale, which is what vLLM's
``MistralLarge3ForCausalLM`` runs. The releases have no config.json: every setting
is read from ``params.json``. Base and Instruct share the architecture. Vision is
not ported.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torchtitan.config.parallelism import ParallelismConfig
from .flavors import make_model_config
from .large3_state_dict_adapter import MistralLarge3StateDictAdapter
from .model import Mistral4Model

__all__ = [
    "MistralLarge3Model",
    "MODEL_FLAVORS",
    "build_model_config",
    "params_to_hf",
]

MODEL_FLAVORS = ("large3_675b",)

# Not in params.json: <pad> in the released tokenizer, and DeepSeek-V3's init.
_PAD_TOKEN_ID = 11
_INITIALIZER_RANGE = 0.02

_PARAMS = {
    "dim",
    "n_layers",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "hidden_dim",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "norm_eps",
    "vocab_size",
    "tied_embeddings",
    "rope_theta",
    "max_position_embeddings",
    "yarn",
    "llama_4_scaling",
    "moe",
}
# Vision, the FP8 description of the weights and the serving context length.
_IGNORED_PARAMS = {"vision_encoder", "quantization_config", "max_seq_len"}
_MOE_KEYS = {
    "expert_hidden_dim": "moe_intermediate_size",
    "first_k_dense_replace": "first_k_dense_replace",
    "num_experts": "n_routed_experts",
    "num_experts_per_tok": "num_experts_per_tok",
    "num_shared_experts": "n_shared_experts",
    "num_expert_groups": "n_group",
    "num_expert_groups_per_tok": "topk_group",
    "routed_scale": "routed_scaling_factor",
}
# Training-run settings that do not change the computation.
_IGNORED_MOE = {"expert_model_parallel", "expert_parallel"}


class MistralLarge3Model(Mistral4Model):
    state_dict_adapter_cls = MistralLarge3StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Mistral4Model.Config):
        pass


def params_to_hf(params: dict[str, Any]) -> dict[str, Any]:
    """The released ``params.json`` as a HF ``Mistral4Config`` dict (vLLM's mapping)."""
    unknown = set(params) - _PARAMS - _IGNORED_PARAMS
    missing = _PARAMS - {"head_dim"} - set(params)
    if unknown or missing:
        raise ValueError(
            f"Unexpected Mistral Large 3 params.json: unknown {sorted(unknown)}, "
            f"missing {sorted(missing)}."
        )
    moe = dict(params["moe"])
    if moe.pop("route_every_n") != 1:
        raise ValueError("Mistral Large 3 needs moe.route_every_n == 1.")
    unknown = set(moe) - set(_MOE_KEYS) - _IGNORED_MOE
    if unknown:
        raise ValueError(f"Unknown Mistral Large 3 moe settings: {sorted(unknown)}")
    yarn = dict(params["yarn"])
    if yarn.pop("apply_scale"):
        raise ValueError("Mistral Large 3 needs yarn.apply_scale false.")
    llama_4 = params["llama_4_scaling"]
    original = yarn.pop("original_max_position_embeddings")
    if llama_4["original_max_position_embeddings"] != original:
        raise ValueError("The YaRN and llama-4 scaling context lengths differ.")
    rope = {
        "rope_type": "yarn",
        "rope_theta": params["rope_theta"],
        "factor": float(yarn.pop("factor")),
        "original_max_position_embeddings": original,
        "beta_fast": float(yarn.pop("beta")),
        "beta_slow": float(yarn.pop("alpha")),
        # No magnitude correction, on cos/sin or on the softmax scale.
        "attention_factor": 1.0,
        "llama_4_scaling_beta": llama_4["beta"],
    }
    if yarn:
        raise ValueError(f"Unknown Mistral Large 3 yarn settings: {sorted(yarn)}")
    head_dim = params["qk_nope_head_dim"] + params["qk_rope_head_dim"]
    if params.get("head_dim", head_dim) != head_dim:
        raise ValueError("head_dim must equal qk_nope_head_dim + qk_rope_head_dim.")
    return {
        "hidden_size": params["dim"],
        "intermediate_size": params["hidden_dim"],
        "num_hidden_layers": params["n_layers"],
        "num_attention_heads": params["n_heads"],
        "num_key_value_heads": params["n_kv_heads"],
        **{
            k: params[k]
            for k in (
                "q_lora_rank",
                "kv_lora_rank",
                "qk_nope_head_dim",
                "qk_rope_head_dim",
                "v_head_dim",
                "vocab_size",
                "max_position_embeddings",
            )
        },
        **{hf: moe[key] for key, hf in _MOE_KEYS.items()},
        "norm_topk_prob": True,
        "hidden_act": "silu",
        "rms_norm_eps": params["norm_eps"],
        "attention_bias": False,
        "tie_word_embeddings": params["tied_embeddings"],
        "rope_parameters": rope,
        "rope_interleave": True,
        "initializer_range": _INITIALIZER_RANGE,
        "pad_token_id": _PAD_TOKEN_ID,
    }


def load_hf_config(hf_assets_path: str | None) -> dict[str, Any]:
    if hf_assets_path is None:
        raise ValueError(
            "Mistral Large 3 reads its settings from params.json: pass hf_assets_path"
        )
    with open(Path(hf_assets_path) / "params.json") as f:
        return params_to_hf(json.load(f))


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    hf_assets_path: str | None = None,
) -> MistralLarge3Model.Config:
    """Settings come from ``hf_assets_path``/params.json."""
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Mistral Large 3 flavor {flavor}: {MODEL_FLAVORS}")
    hf = load_hf_config(hf_assets_path)
    max_context_len = hf["max_position_embeddings"]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    # pyrefly: ignore [bad-return]
    return make_model_config(
        hf,
        attn_backend,
        seq_len=context_len,
        parallelism=parallelism,
        model_config_cls=MistralLarge3Model.Config,
    )
