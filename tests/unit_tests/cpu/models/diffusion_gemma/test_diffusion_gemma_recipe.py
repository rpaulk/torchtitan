# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The released size's config and key mapping (from a copy of the release's config.json), the
recipe, and the trainer-facing preprocessing."""

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from torchtitan.components.data.dataset import TextSequence
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.diffusion_gemma import build_model_config, flavors
from torchtitan_recipes.models import diffusiongemma as recipes
from torchtitan_recipes.models.diffusiongemma_loss import DiffusionCollator

_CONFIG = Path(__file__).parent / "configs" / "diffusiongemma-26B-A4B-it"


@pytest.fixture
def released_config(monkeypatch):
    load = flavors.load_hf_config
    monkeypatch.setattr(flavors, "load_hf_config", lambda path: load(str(_CONFIG)))


def test_released_keys_match_hf(released_config):
    """Every HF parameter and persistent buffer has a place, and nothing is left over."""
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "DiffusionGemmaForBlockDiffusion"):
        pytest.skip("this transformers has no DiffusionGemma")
    config = build_model_config(
        "26b_a4b", parallelism=ParallelismConfig(), seq_len=64, hf_assets_path="x"
    )
    with torch.device("meta"):
        model = config.build()
        hf = tf.DiffusionGemmaForBlockDiffusion(tf.AutoConfig.from_pretrained(_CONFIG))
    hf_shapes = {
        k: v.shape
        for k, v in hf.state_dict().items()
        # Tied: the release stores the text weights under the decoder only.
        if k != "lm_head.weight"
        and not (
            k.startswith("model.encoder.language_model.")
            and not k.endswith("layer_scalar")
        )
    }
    adapter = model.state_dict_adapter_cls(config, None)
    ours = adapter.to_hf(model.state_dict())
    assert {k: v.shape for k, v in ours.items()} == hf_shapes
    back = adapter.from_hf(ours)
    assert set(model.state_dict()) - set(back) <= {"lm_head.weight"}


def test_resaved_config_gives_the_same_model(released_config):
    """transformers re-saves the global head settings as per_layer_config."""
    release = json.loads((_CONFIG / "config.json").read_text())
    text = release["text_config"]
    heads = dict(
        head_dim=text.pop("global_head_dim"),
        num_key_value_heads=text.pop("num_global_key_value_heads"),
    )
    text["per_layer_config"] = {
        f"{i:02d}": heads
        for i, kind in enumerate(text["layer_types"])
        if kind == "full_attention"
    }
    original = json.loads((_CONFIG / "config.json").read_text())
    assert flavors._released(release)["spec"] == flavors._released(original)["spec"]


def test_recipe_freezes_the_router(released_config):
    config = recipes.diffusiongemma_26b_a4b_it_sft()
    frozen = config.optim.optimizer.optimizers[0]
    assert frozen.lr == 0.0
    with torch.device("meta"):
        model = config.model.build()
    router = [n for n, _ in model.named_parameters() if re.match(frozen.pattern, n)]
    assert len(router) == 3 * 30


@pytest.mark.parametrize("axis", ["tensor", "expert", "context", "pipeline"])
def test_unsupported_parallelism_rejected(axis):
    parallelism = ParallelismConfig(**{f"{axis}_parallel_degree": 2})
    with pytest.raises(ValueError, match=f"{axis} parallelism"):
        build_model_config("debugmodel", parallelism=parallelism, seq_len=16)


class _Context:
    num_tokens_per_microbatch = 48
    max_context_length = 48
    num_mtp_layers = 0


def test_collator_and_preprocess_inputs():
    collator = DiffusionCollator(DiffusionCollator.Config(), context=_Context())
    tokens = np.arange(100, 121)
    labels = tokens[1:].copy()
    labels[:5] = IGNORE_INDEX
    batch = collator([TextSequence(input_ids=tokens[:-1], labels=labels)])
    assert batch.loss_token_counts.item() == 1

    config = build_model_config(
        "debugmodel", parallelism=ParallelismConfig(), seq_len=48
    )
    with torch.device("meta"):
        model = config.build()
    torch.manual_seed(0)
    inputs, out_labels, model_kwargs, loss_kwargs = model.preprocess_inputs(
        batch.to_input_dict("cpu"),
        parallelism_context=None,
        parallelism=ParallelismConfig(),
    )
    canvas = config.canvas_length
    assert inputs.shape == (49,) and out_labels.shape == (49 + canvas,)
    assert inputs[:21].tolist() == tokens.tolist()  # the closing token is back
    assert model_kwargs["prefix_length"].item() == 21
    assert (model_kwargs["cutoff"].item() - 6) % canvas == 0  # response starts at 6
    assert out_labels[:20].tolist() == tokens[1:].tolist()
    assert (out_labels[20:49] == IGNORE_INDEX).all()
    assert model_kwargs["canvas_ids"].shape == (canvas,) and not loss_kwargs


def test_preprocess_rejects_packed_documents():
    config = build_model_config(
        "debugmodel", parallelism=ParallelismConfig(), seq_len=16
    )
    with torch.device("meta"):
        model = config.build()
    positions = torch.tensor([0, 1, 2, 0, 1, 2])
    with pytest.raises(ValueError, match="one conversation"):
        model.preprocess_inputs(
            dict(
                input=torch.arange(6),
                labels=torch.arange(6),
                positions=positions,
                padding_mask=torch.zeros(6, dtype=torch.bool),
            ),
            parallelism_context=None,
            parallelism=ParallelismConfig(),
        )
