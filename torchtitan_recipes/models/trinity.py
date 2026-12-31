# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Arcee Trinity recipes: ``--module torchtitan_recipes.models.trinity``."""

from torchtitan.models.afm.trinity import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data


def _spec(name: str, hf_name: str, flavor: str) -> common.ModelSpec:
    return common.ModelSpec(
        name=name,
        hf_name=hf_name,
        build_model_config=build_model_config,
        flavor=flavor,
        # The base checkpoints' own template, without the {% generation %} tags.
        chat_template="trinity_chatml.jinja",
        end_of_turn_token="<|im_end|>",
        lora_targets=("wqkv", "wo", "gate_proj", "w13", "w2"),
    )


NANO = _spec("trinity_nano", "Trinity-Nano-Base", "6B")
MINI = _spec("trinity_mini", "Trinity-Mini-Base", "26B")
# ``export_lora`` builds from SPEC; the model's settings come from the assets'
# config.json, so it merges either size.
SPEC = NANO


def trinity_nano_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(
        common.pretrain(NANO, hf_assets_path=hf_assets_path)
    )


def trinity_nano_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(
        common.continued_pretrain(NANO, hf_assets_path=hf_assets_path)
    )


def trinity_nano_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(common.sft(NANO, hf_assets_path=hf_assets_path))


def trinity_nano_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(common.lora(NANO, hf_assets_path=hf_assets_path))


def trinity_mini_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(
        common.pretrain(MINI, hf_assets_path=hf_assets_path)
    )


def trinity_mini_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(
        common.continued_pretrain(MINI, hf_assets_path=hf_assets_path)
    )


def trinity_mini_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(common.sft(MINI, hf_assets_path=hf_assets_path))


def trinity_mini_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(common.lora(MINI, hf_assets_path=hf_assets_path))
