# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Amazon Ergo recipes: ``--module torchtitan_recipes.models.ergo``.

Ergo has 1.1T parameters (2.2 TB in bfloat16), so these need several nodes. The
experts are split over ``expert_parallel_degree`` GPUs, and FSDP shards all
weights over all GPUs. Weights, gradients and optimizer states are bfloat16,
except the parameters HF keeps in float32.

Parameters and gradients alone are 4.4 TB. AdamW adds another 4.4 TB of state,
so full training with these recipes needs more GPU memory than that.

Not verified: there is no real-weight comparison with HF and no training run of
the released model; only tiny random models were tested.

Set ``ERGO_HF_ASSETS_PATH`` to the released ``Amazon-FMR/Ergo-bf16`` directory.
The weights are under the Amazon Ergo Open-Weights License.
"""

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.ergo import build_model_config
from torchtitan.trainer import Trainer

from . import common, local_data

SPEC = common.ModelSpec(
    name="ergo",
    hf_name="Ergo-bf16",
    build_model_config=build_model_config,
    flavor="55b",
    chat_template="",
    end_of_turn_token="<ctrl100>",
    lora_targets=(),
)


def _distributed(config: Trainer.Config, expert_parallel_degree: int) -> Trainer.Config:
    config.parallelism = ParallelismConfig(
        expert_parallel_degree=expert_parallel_degree
    )
    config.model = build_model_config(
        SPEC.flavor,
        seq_len=config.model.max_context_length,  # pyrefly: ignore[missing-attribute]
        parallelism=config.parallelism,
        hf_assets_path=config.hf_assets_path,
    )
    config.precision = PrecisionConfig(dtype="bfloat16")
    # Loading and exporting 2.2 TB takes longer than the default 100 s timeout.
    config.comm.train_timeout_seconds = 3600
    return config


def ergo_pretrain(
    hf_assets_path: str | None = None, expert_parallel_degree: int = 8
) -> Trainer.Config:
    config = common.pretrain(SPEC, hf_assets_path=hf_assets_path)
    return local_data.with_local_data(_distributed(config, expert_parallel_degree))


def ergo_cpt(
    hf_assets_path: str | None = None, expert_parallel_degree: int = 8
) -> Trainer.Config:
    config = common.continued_pretrain(SPEC, hf_assets_path=hf_assets_path)
    return local_data.with_local_data(_distributed(config, expert_parallel_degree))


def ergo_sft(
    hf_assets_path: str | None = None, expert_parallel_degree: int = 8
) -> Trainer.Config:
    config = common.sft(SPEC, hf_assets_path=hf_assets_path)
    config = local_data.with_chat_data(
        config,
        # The tokenizer's own chat template.
        common.TemplateChatProcessor.Config(
            messages_fn=common.dolly_messages,
            end_of_turn_token=SPEC.end_of_turn_token,
        ),
    )
    return _distributed(config, expert_parallel_degree)
