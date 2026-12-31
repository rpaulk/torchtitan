# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EuroLLM, Salamandra, ALIA, MinervaE (not verified) and Luciole recipes.

``--module torchtitan_recipes.models.europe``. Each model in ``SPECS`` has
``<name>_pretrain``, ``<name>_cpt``, ``<name>_sft`` and ``<name>_lora``, with
FlexAttention on all layers; Luciole's SFT and LoRA are ``<name>_instruct_*``,
starting from the instruct checkpoint. Settings are read from the checkpoint's
config.json at ``./assets/hf/<checkpoint>`` or ``<NAME>_HF_ASSETS_PATH``.
Data is as in ``local_data``. Learning rates and step counts are untuned.

Teuken has no recipe: it ships no ``tokenizer.json``.
"""

from collections.abc import Callable
from dataclasses import replace
from functools import partial

from torchtitan.models import gpt_oss, llama3, nemotron3
from torchtitan.models.llama3 import nemotron
from torchtitan.trainer import Trainer

from . import common, local_data

_END = "<|im_end|>"
# For base checkpoints, which ship no chat template.
_CHATML = "lfm2_chatml.jinja"
_DENSE = ("wqkv", "wo", "w13", "w2")


def _spec(
    name: str, hf_name: str, build: Callable, flavor: str, **kwargs
) -> common.ModelSpec:
    return common.ModelSpec(
        name=name,
        hf_name=hf_name,
        build_model_config=build,
        flavor=flavor,
        # pyrefly: ignore [bad-argument-type]
        **{
            "chat_template": _CHATML,
            "end_of_turn_token": _END,
            "lora_targets": _DENSE,
            **kwargs,
        },
    )


def _llama(name: str, hf_name: str) -> common.ModelSpec:
    return _spec(name, hf_name, llama3.build_model_config, "hf_config")


def _luciole(name: str, hf_name: str, size: str) -> common.ModelSpec:
    targets = ("wqkv", "wo", "up_proj", "down_proj")
    build, flavor = nemotron.build_model_config, size
    if size == "8B":  # the hybrid Mamba-2 release
        targets += ("in_proj", "out_proj")
        build, flavor = nemotron3.build_model_config, "luciole_8b"
    # An empty template name keeps the released one.
    return _spec(name, hf_name, build, flavor, chat_template="", lora_targets=targets)


SPECS = (
    _llama("eurollm_1_7b", "EuroLLM-1.7B-2512"),
    _llama("eurollm_9b", "EuroLLM1.5-9B-Base"),
    _llama("eurollm_22b", "EuroLLM-22B-2512"),
    _llama("salamandra_2b", "salamandra-2b"),
    _llama("salamandra_7b", "salamandra-7b"),
    _llama("alia_40b", "ALIA-40b"),
    # Not verified, see models/gpt_oss/README.md.
    _spec(
        "minervae_20b",
        "MinervaE-20B-A3B-Base",
        gpt_oss.build_model_config,
        "minervae-20b",
    ),
    _luciole("luciole_1b", "Luciole-1B-Base", "1B"),
    _luciole("luciole_8b", "Luciole-8B-Base", "8B"),
    _luciole("luciole_23b", "Luciole-23B-Base", "23B"),
)


def _chat_spec(spec: common.ModelSpec) -> common.ModelSpec:
    """The checkpoint SFT and LoRA start from."""
    if spec.chat_template:
        return spec
    # Luciole's base tokenizer has no turn tokens.
    return replace(
        spec,
        name=f"{spec.name}_instruct",
        hf_name=spec.hf_name.replace("Base", "Instruct-1.1"),
    )


def _text(
    recipe: Callable, spec: common.ModelSpec, hf_assets_path: str | None = None
) -> Trainer.Config:
    config = recipe(spec, attn_backend="flex", hf_assets_path=hf_assets_path)
    return local_data.with_local_data(config)


def _chat(
    recipe: Callable, spec: common.ModelSpec, hf_assets_path: str | None = None
) -> Trainer.Config:
    config = recipe(spec, attn_backend="flex", hf_assets_path=hf_assets_path)
    template = spec.chat_template
    processor = common.TemplateChatProcessor.Config(
        messages_fn=common.dolly_messages,
        end_of_turn_token=spec.end_of_turn_token,
        chat_template_path=(
            str(common.CHAT_TEMPLATE_DIR / template) if template else None
        ),
    )
    return local_data.with_chat_data(config, processor)


for _base in SPECS:
    globals()[f"{_base.name}_pretrain"] = partial(_text, common.pretrain, _base)
    globals()[f"{_base.name}_cpt"] = partial(_text, common.continued_pretrain, _base)
    _tuned = _chat_spec(_base)
    globals()[f"{_tuned.name}_sft"] = partial(_chat, common.sft, _tuned)
    globals()[f"{_tuned.name}_lora"] = partial(_chat, common.lora, _tuned)
