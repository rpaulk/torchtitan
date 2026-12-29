# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""LFM2.5 1.2B recipes: ``--module torchtitan_recipes.models.lfm2``."""

from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.lfm2 import build_model_config
from torchtitan.trainer import Trainer

from . import common
from .hybrid_data import apply_environment

SPEC = common.ModelSpec(
    name="lfm2_1_2b",
    hf_name="LFM2.5-1.2B-Base",
    build_model_config=build_model_config,
    flavor="1.2B",
    # Plain ChatML: what the released template renders for text-only chats.
    chat_template="lfm2_chatml.jinja",
    end_of_turn_token="<|im_end|>",
    lora_targets=("wqkv", "wo", "w13", "w2", "in_proj", "out_proj"),
)


def _finish(config: Trainer.Config) -> Trainer.Config:
    # Recompute every layer: long sequences are memory heavy.
    config.activation_remat = FullActivationRematConfig()
    return apply_environment(config)


def lfm2_1_2b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return _finish(
        common.pretrain(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    )


def lfm2_1_2b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return _finish(
        common.continued_pretrain(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    )


def lfm2_1_2b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _finish(
        common.sft(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    )


def lfm2_1_2b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return _finish(
        common.lora(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    )
