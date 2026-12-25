# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The recipes' initial HF load: safetensors on disk -> CheckpointManager -> native model (CPU)."""

import pytest
import torch

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.config.parallelism import ParallelismConfig

from torchtitan.experiments.gemma4 import build_model_config

pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")
from transformers import Gemma4ForCausalLM  # noqa: E402

from .test_gemma4_hf_parity import (  # noqa: E402
    _hf_config,
    _randomize,
)


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
def test_initial_load_in_hf(flavor, tmp_path):
    torch.manual_seed(0)
    hf = Gemma4ForCausalLM(_hf_config(flavor)).float().eval()
    _randomize(hf)
    released = {
        "model.language_model." + k[len("model.") :]: v.contiguous()
        for k, v in hf.state_dict().items()
        if k.startswith("model.")
    }
    # Released checkpoints also hold the multimodal towers.
    released["model.vision_tower.dummy.weight"] = torch.zeros(1)

    cfg = build_model_config(
        flavor, parallelism=ParallelismConfig(), attn_backend="sdpa", seq_len=64
    )
    model = cfg.build()
    model.init_states()
    # What TrainingEngine does with the recipe's model config.
    adapter_cls = type(model).state_dict_adapter_cls
    assert adapter_cls is not None, "Gemma4Model has no state_dict_adapter_cls"
    for i in adapter_cls(cfg, None).kv_shared:
        for name in ("k_proj", "v_proj", "k_norm"):
            released[f"model.language_model.layers.{i}.self_attn.{name}.weight"] = (
                torch.zeros(1)
            )
    safetensors_torch.save_file(released, tmp_path / "model.safetensors")

    manager = CheckpointManager.Config(
        initial_load_in_hf=True, load_only=True, keep_latest_k=0
    ).build(
        model_parts=[model],
        optimizers=None,
        lr_schedulers=None,
        ema=None,
        extra_states={},
        sd_adapter=adapter_cls(cfg, str(tmp_path)),
        base_folder=str(tmp_path / "out"),
    )
    assert manager.load()

    tokens = torch.randint(0, cfg.vocab_size, (1, 24))
    model.eval()
    with torch.no_grad():
        ref = hf(input_ids=tokens, use_cache=False).logits
        out = model(tokens)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
