# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Stanford Marin 8B (base, instruct) and 32B (base) recipes.

``--module torchtitan_recipes.models.marin``; see ``MARIN_APRIEL_RNJ_RECIPES.md``.
"""

from types import ModuleType

from torchtitan.models.llama3 import marin as llama3_marin
from torchtitan.models.qwen3 import marin as qwen3_marin
from torchtitan.trainer import Trainer

from . import common, local_data

# The released training length (max_position_embeddings).
_SEQ_LEN = 4096
_LORA_TARGETS = ("wqkv", "wo", "w13", "w2")


def _spec(
    name: str, hf_name: str, flavor: str, architecture: ModuleType
) -> common.ModelSpec:
    return common.ModelSpec(
        name=name,
        hf_name=hf_name,
        build_model_config=architecture.build_model_config,
        flavor=flavor,
        chat_template="marin_base.jinja",
        end_of_turn_token="<|eot_id|>",
        lora_targets=_LORA_TARGETS,
    )


SPEC_8B = _spec("marin_8b", "marin-8b-base", "8B", llama3_marin)
SPEC_8B_INSTRUCT = _spec(
    "marin_8b_instruct", "marin-8b-instruct", "8B", llama3_marin
)
SPEC_32B = _spec("marin_32b", "marin-32b-base", "32B", qwen3_marin)


def _processor(spec: common.ModelSpec) -> local_data.ReleasedChatProcessor.Config:
    # The base checkpoints ship no chat template; the instruct one has its own.
    path = None
    if spec is not SPEC_8B_INSTRUCT:
        path = str(common.CHAT_TEMPLATE_DIR / spec.chat_template)
    return local_data.ReleasedChatProcessor.Config(
        messages_fn=common.dolly_messages,
        end_of_turn_token=spec.end_of_turn_token,
        chat_template_path=path,
    )


def _pretrain(spec: common.ModelSpec, assets: str | None) -> Trainer.Config:
    config = common.pretrain(
        spec, seq_len=_SEQ_LEN, attn_backend="flex", hf_assets_path=assets
    )
    return local_data.with_text_data(config)


def _cpt(spec: common.ModelSpec, assets: str | None) -> Trainer.Config:
    config = common.continued_pretrain(
        spec, seq_len=_SEQ_LEN, attn_backend="flex", hf_assets_path=assets
    )
    return local_data.with_text_data(config)


def _sft(spec: common.ModelSpec, assets: str | None) -> Trainer.Config:
    config = common.sft(spec, attn_backend="flex", hf_assets_path=assets)
    return local_data.with_chat_data(config, _processor(spec))


def _lora(spec: common.ModelSpec, assets: str | None) -> Trainer.Config:
    config = common.lora(spec, attn_backend="flex", hf_assets_path=assets)
    return local_data.with_chat_data(config, _processor(spec))


def marin_8b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return _pretrain(SPEC_8B, hf_assets_path)


def marin_8b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return _cpt(SPEC_8B, hf_assets_path)


def marin_8b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _sft(SPEC_8B, hf_assets_path)


def marin_8b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return _lora(SPEC_8B, hf_assets_path)


def marin_8b_instruct_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _sft(SPEC_8B_INSTRUCT, hf_assets_path)


def marin_8b_instruct_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return _lora(SPEC_8B_INSTRUCT, hf_assets_path)


def marin_32b_pretrain(hf_assets_path: str | None = None) -> Trainer.Config:
    return _pretrain(SPEC_32B, hf_assets_path)


def marin_32b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    return _cpt(SPEC_32B, hf_assets_path)


def marin_32b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    return _sft(SPEC_32B, hf_assets_path)


def marin_32b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    return _lora(SPEC_32B, hf_assets_path)
