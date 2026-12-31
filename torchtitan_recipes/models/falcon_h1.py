# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Falcon-H1 1.5B recipes: ``--module torchtitan_recipes.models.falcon_h1``."""

from torchtitan.models.falcon_h1 import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data

SPEC = common.ModelSpec(
    name="falcon_h1_1_5b",
    hf_name="Falcon-H1-1.5B-Base",
    build_model_config=build_model_config,
    flavor="1.5B",
    # The base tokenizer has no ChatML tokens (the Instruct release adds them),
    # so turns use its Llama 3 style header tokens.
    chat_template="falcon_h1_base.jinja",
    end_of_turn_token="<|eot_id|>",
    lora_targets=("wqkv", "wo", "w13", "w2", "in_proj", "out_proj"),
)


def falcon_h1_1_5b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(
        common.pretrain(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    )


def falcon_h1_1_5b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(
        common.continued_pretrain(
            SPEC, attn_backend="flex", hf_assets_path=hf_assets_path
        )
    )


def falcon_h1_1_5b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(
        common.sft(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    )


def falcon_h1_1_5b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return local_data.with_local_data(
        common.lora(SPEC, attn_backend="flex", hf_assets_path=hf_assets_path)
    )
