# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OLMo Hybrid 7B recipes: ``--module torchtitan_recipes.models.olmo_hybrid``."""

from torchtitan.models.olmo_hybrid import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data

SPEC = common.ModelSpec(
    name="olmo_hybrid_7b",
    hf_name="Olmo-Hybrid-7B",
    build_model_config=build_model_config,
    flavor="7B",
    # The template of allenai/Olmo-Hybrid-Instruct-DPO-7B, as OLMo 3's.
    chat_template="olmo3_instruct.jinja",
    end_of_turn_token="<|endoftext|>",
    lora_targets=("wqkv", "wo", "w13", "w2", "in_proj", "out_proj"),
)


def olmo_hybrid_7b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(
        common.pretrain(SPEC, hf_assets_path=hf_assets_path)
    )


def olmo_hybrid_7b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(
        common.continued_pretrain(SPEC, hf_assets_path=hf_assets_path)
    )


def olmo_hybrid_7b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(common.sft(SPEC, hf_assets_path=hf_assets_path))


def olmo_hybrid_7b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(common.lora(SPEC, hf_assets_path=hf_assets_path))
