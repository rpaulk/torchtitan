# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral Large 3 675B (text model) recipes.

``--module torchtitan_recipes.models.mistral_large3``. The released folders are
used as they are (Mistral's format, ``params.json``); point
``MISTRAL_LARGE_3_675B_BASE_HF_ASSETS_PATH`` or
``MISTRAL_LARGE_3_675B_INSTRUCT_HF_ASSETS_PATH`` at them.

The weights are about 1.35 TB in bfloat16. The full-weight recipes train in
bfloat16: a float32 full32 run of this size failed. Full-weight training (``pretrain``,
``cpt``, ``sft``) also holds gradients and two AdamW moments of that size, about
5.4 TB in all. The recipes keep the moments in pinned host memory, which leaves
about 170 GB of weights and gradients per GPU on 16 GPUs with FSDP, plus about
1.35 TB of host memory on each of two 8-GPU nodes. Run with
``PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_max_round_threshold_mb:1``.
``lora`` adds little to the weights. Expert, tensor and context parallelism are
not supported. Exports are text only,
unquantized, in the released tensor names; copy ``params.json`` without its
``quantization_config`` and the tokenizer files next to them.
"""

from dataclasses import replace

from torchtitan.models.mistral4.large3 import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data

SPEC_BASE = common.ModelSpec(
    name="mistral_large_3_675b_base",
    hf_name="Mistral-Large-3-675B-Base-2512",
    build_model_config=build_model_config,
    flavor="large3_675b",
    chat_template="",
    end_of_turn_token="</s>",
    # The expert weights are grouped and take no LoRA.
    lora_targets=("wq_b", "wkv_b", "wo", "w13", "w2"),
)
SPEC_INSTRUCT = replace(
    SPEC_BASE,
    name="mistral_large_3_675b_instruct",
    hf_name="Mistral-Large-3-675B-Instruct-2512",
)


def _slow_io(config: Trainer.Config) -> Trainer.Config:
    # Loading this size takes far longer than the default collective timeout.
    config.comm.train_timeout_seconds = 7200
    return config


def _full_weights(config: Trainer.Config) -> Trainer.Config:
    """Full bfloat16 and every AdamW moment in host memory; see the docstring."""
    config.precision.dtype = "bfloat16"
    optimizers = config.optim.optimizer.optimizers
    optimizers[0] = replace(optimizers[0], moment_cpu_offload_fraction=1.0)
    return _slow_io(config)


def _chat_processor() -> local_data.ReleasedChatProcessor.Config:
    # The Instruct tokenizer's own template.
    return local_data.ReleasedChatProcessor.Config(
        messages_fn=common.dolly_messages,
        end_of_turn_token=SPEC_INSTRUCT.end_of_turn_token,
    )


def mistral_large_3_675b_pretrain(
    hf_assets_path: str | None = None,
) -> Trainer.Config:
    config = common.pretrain(
        SPEC_BASE, attn_backend="flex", hf_assets_path=hf_assets_path
    )
    return local_data.with_text_data(_full_weights(config))


def mistral_large_3_675b_cpt(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.continued_pretrain(
        SPEC_BASE, attn_backend="flex", hf_assets_path=hf_assets_path
    )
    return local_data.with_text_data(_full_weights(config))


def mistral_large_3_675b_sft(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.sft(
        SPEC_INSTRUCT, attn_backend="flex", hf_assets_path=hf_assets_path
    )
    return local_data.with_chat_data(_full_weights(config), _chat_processor())


def mistral_large_3_675b_lora(hf_assets_path: str | None = None) -> Trainer.Config:
    config = common.lora(
        SPEC_INSTRUCT, attn_backend="flex", hf_assets_path=hf_assets_path
    )
    return local_data.with_chat_data(_slow_io(config), _chat_processor())
