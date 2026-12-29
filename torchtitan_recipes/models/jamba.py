# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Jamba2 3B recipes: ``--module torchtitan_recipes.models.jamba``."""

from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.jamba import build_model_config
from torchtitan.trainer import Trainer

from . import common
from .hybrid_data import apply_environment

SPEC = common.ModelSpec(
    name="jamba2_3b",
    hf_name="AI21-Jamba2-3B",
    build_model_config=build_model_config,
    flavor="3B",
    # The released checkpoint's own template (Apache 2.0). ``dt_proj`` is not a
    # LoRA target: the mixer reads its weight directly.
    chat_template="jamba2_instruct.jinja",
    end_of_turn_token="<|im_end|>",
    lora_targets=("wqkv", "wo", "w13", "w2", "in_proj", "x_proj", "out_proj"),
)


def _finish(config: Trainer.Config) -> Trainer.Config:
    # The Mamba mixers need full recomputation to fit long sequences in memory.
    config.activation_remat = FullActivationRematConfig()
    return apply_environment(config)


def jamba2_3b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return _finish(
        common.pretrain(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    )


def jamba2_3b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return _finish(
        common.continued_pretrain(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    )


def jamba2_3b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _finish(
        common.sft(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    )


def jamba2_3b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return _finish(
        common.lora(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    )
