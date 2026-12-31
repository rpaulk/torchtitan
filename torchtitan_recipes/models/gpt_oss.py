# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GPT-OSS 20B and 120B recipes: ``--module torchtitan_recipes.models.gpt_oss``.

The released checkpoints hold the expert weights in MXFP4; the recipes that
start from them dequantize on load and train and export in bfloat16. FlexAttention
is used because the attention sinks need a backward through the softmax ``lse``.
"""

import os
from dataclasses import replace
from functools import partial

from torchtitan.models.gpt_oss import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data

SPEC_20B = common.ModelSpec(
    name="gpt_oss_20b",
    hf_name="gpt-oss-20b",
    build_model_config=build_model_config,
    flavor="20b",
    chat_template="",
    # The released template ends the final assistant turn with <|return|>.
    end_of_turn_token="<|return|>",
    lora_targets=("wqkv", "wo", "w13", "w2"),
)
SPEC_120B = replace(
    SPEC_20B, name="gpt_oss_120b", hf_name="gpt-oss-120b", flavor="120b"
)


def _slow_export(config: Trainer.Config) -> Trainer.Config:
    # Consolidating the HF export of these sizes on network storage takes
    # longer than the default 100 s collective timeout.
    config.comm.train_timeout_seconds = 1800
    return config


def _pretrain(spec: common.ModelSpec, hf_assets_path: str | None) -> Trainer.Config:
    # From random weights the experts need the load-balancing loss.
    spec = replace(
        spec,
        build_model_config=partial(build_model_config, load_balance_loss_coeff=1e-3),
    )
    config = common.pretrain(spec, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_local_data(_slow_export(config))


def _from_released(config: Trainer.Config) -> Trainer.Config:
    assert config.checkpointer is not None and config.hf_assets_path is not None
    config.checkpointer.initial_load_in_hf_quantized = True
    # The quantized load needs an explicit, absolute source.
    config.checkpointer.initial_load_path = os.path.abspath(config.hf_assets_path)
    return _slow_export(config)


def _cpt(spec: common.ModelSpec, hf_assets_path: str | None) -> Trainer.Config:
    config = common.continued_pretrain(
        spec, attn_backend="flex", hf_assets_path=hf_assets_path
    )
    return local_data.with_local_data(_from_released(config))


def _chat_processor(spec: common.ModelSpec) -> common.TemplateChatProcessor.Config:
    # The tokenizer's own (Harmony) template.
    return common.TemplateChatProcessor.Config(
        messages_fn=common.dolly_messages, end_of_turn_token=spec.end_of_turn_token
    )


def _sft(spec: common.ModelSpec, hf_assets_path: str | None) -> Trainer.Config:
    config = common.sft(spec, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_chat_data(_from_released(config), _chat_processor(spec))


def _lora(spec: common.ModelSpec, hf_assets_path: str | None) -> Trainer.Config:
    config = common.lora(spec, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_chat_data(_from_released(config), _chat_processor(spec))


def gpt_oss_20b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return _pretrain(SPEC_20B, hf_assets_path)


def gpt_oss_20b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return _cpt(SPEC_20B, hf_assets_path)


def gpt_oss_20b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _sft(SPEC_20B, hf_assets_path)


def gpt_oss_20b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return _lora(SPEC_20B, hf_assets_path)


def gpt_oss_120b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return _pretrain(SPEC_120B, hf_assets_path)


def gpt_oss_120b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return _cpt(SPEC_120B, hf_assets_path)


def gpt_oss_120b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _sft(SPEC_120B, hf_assets_path)


def gpt_oss_120b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return _lora(SPEC_120B, hf_assets_path)
