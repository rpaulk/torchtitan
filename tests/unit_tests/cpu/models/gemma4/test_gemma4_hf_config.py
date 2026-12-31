# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The released flavors match the released config.json files in ``configs/``."""

import json
import re
from pathlib import Path

import pytest

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.gemma4 import build_model_config, MODEL_FLAVORS
from torchtitan.models.gemma4.audio_encoder import Gemma4AudioEncoder
from torchtitan.models.gemma4.flavors import _create_gemma4_config
from torchtitan.models.gemma4.model import GLOBAL, SLIDING
from torchtitan.models.gemma4.multimodal import (
    ALL_BIDIRECTIONAL,
    CAUSAL,
    ENCODERS,
    SLIDING_BIDIRECTIONAL,
)
from torchtitan.models.gemma4.vision_encoder import (
    Gemma4VisionEmbedder,
    Gemma4VisionEncoder,
)

_CONFIGS = Path(__file__).parent / "configs"
_DIRS = {
    "e2b": "gemma-4-E2B",
    "e4b": "gemma-4-E4B",
    "12b": "gemma-4-12B",
    "26b_a4b": "gemma-4-26B-A4B",
    "31b": "gemma-4-31B",
}


def _hf(flavor):
    return json.loads((_CONFIGS / _DIRS[flavor] / "config.json").read_text())


def _text_spec(text):
    kinds = {"full_attention": GLOBAL, "sliding_attention": SLIDING}
    rope = {kinds[k]: v for k, v in text["rope_parameters"].items()}
    moe = bool(text.get("enable_moe_block"))
    return dict(
        dim=text["hidden_size"],
        n_layers=text["num_hidden_layers"],
        n_heads=text["num_attention_heads"],
        n_kv_heads=text["num_key_value_heads"],
        hidden_dim=text["intermediate_size"],
        head_dim=text["head_dim"],
        global_head_dim=text["global_head_dim"],
        global_kv_heads=text.get("num_global_key_value_heads"),
        attention_k_eq_v=text["attention_k_eq_v"],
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
        num_kv_shared_layers=text["num_kv_shared_layers"],
        double_wide_mlp=text["use_double_wide_mlp"],
        ple_dim=text["hidden_size_per_layer_input"] or None,
        num_experts=text["num_experts"] if moe else None,
        top_k=text["top_k_experts"] if moe else None,
        moe_hidden_dim=text["moe_intermediate_size"] if moe else None,
        final_logit_softcapping=text["final_logit_softcapping"],
    )


def _encoder_spec(hf):
    vision, audio = hf["vision_config"], hf.get("audio_config")
    if "mm_embed_dim" in vision:
        return dict(
            vision_encoder=Gemma4VisionEmbedder.Config(
                dim=vision["mm_embed_dim"],
                patch_dim=vision["model_patch_size"] ** 2 * 3,
                position_embedding_size=vision["mm_posemb_size"],
            ),
            vision_dim=vision["output_proj_dims"],
            audio_dim=audio["output_proj_dims"],
            unified=True,
            image_attention=ALL_BIDIRECTIONAL,
        )
    out = dict(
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
        image_attention=CAUSAL if audio else SLIDING_BIDIRECTIONAL,
    )
    if audio:
        out["audio_encoder"] = Gemma4AudioEncoder.Config(
            dim=audio["hidden_size"],
            out_dim=audio["output_proj_dims"],
            n_layers=audio["num_hidden_layers"],
            n_heads=audio["num_attention_heads"],
            conv_channels=tuple(audio["subsampling_conv_channels"]),
            conv_kernel_size=audio["conv_kernel_size"],
            chunk_size=audio["attention_chunk_size"],
            context_left=audio["attention_context_left"],
            logit_cap=audio["attention_logit_cap"],
            use_clipped_linears=audio["use_clipped_linears"],
            norm_eps=audio["rms_norm_eps"],
        )
        out["audio_dim"] = audio["output_proj_dims"]
    return out


def _canonical(config):
    # param_init holds partials and functions, whose reprs carry addresses.
    return re.sub(r" at 0x[0-9a-f]+", "", repr(config))


@pytest.mark.parametrize("flavor", sorted(_DIRS))
def test_text_flavor_matches_config_json(flavor):
    text = _hf(flavor)["text_config"]
    assert MODEL_FLAVORS[flavor][1] == text["max_position_embeddings"]
    parallelism = ParallelismConfig()
    expected = _create_gemma4_config(
        **_text_spec(text), attn_backend="sdpa", seq_len=256, parallelism=parallelism
    )
    ours = build_model_config(
        flavor, parallelism=parallelism, seq_len=256, attn_backend="sdpa"
    )
    assert _canonical(ours) == _canonical(expected)


@pytest.mark.parametrize("flavor", sorted(_DIRS))
def test_encoders_match_config_json(flavor):
    assert ENCODERS[flavor]() == _encoder_spec(_hf(flavor))


def test_released_flavors_are_the_bundled_configs():
    assert set(_DIRS) == {f for f in MODEL_FLAVORS if not f.startswith("debug")}
