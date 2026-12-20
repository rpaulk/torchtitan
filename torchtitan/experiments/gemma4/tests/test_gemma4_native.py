# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the native Gemma 4 port (models/gemma4): configs and HF key mapping.

Key-map tests read only tensor names/shapes from the released checkpoints under
./assets/hf (skipped when absent; override with GEMMA4_MODELS_ROOT) and build the model on the meta device.
"""

import glob
import os

import pytest
import torch
from safetensors import safe_open

from torchtitan.config.parallelism import ParallelismConfig

from torchtitan.experiments.gemma4 import build_model_config, MODEL_FLAVORS
from torchtitan.experiments.gemma4.state_dict_adapter import Gemma4StateDictAdapter

ROOT = os.environ.get("GEMMA4_MODELS_ROOT", "./assets/hf")
CHECKPOINTS = {
    "e2b": "gemma-4-E2B",
    "e4b": "gemma-4-E4B",
    "12b": "gemma-4-12B",
    "26b_a4b": "gemma-4-26B-A4B",
    "31b": "gemma-4-31B",
}
RECIPES = ["debugmodel", "e2b", "e4b", "12b", "26b_a4b", "31b"]


def _config(flavor, **kw):
    return build_model_config(flavor, parallelism=ParallelismConfig(), **kw)


@pytest.mark.parametrize("flavor", sorted(MODEL_FLAVORS))
def test_flavor_config_builds(flavor):
    cfg = _config(flavor, seq_len=128)
    assert cfg.layers and cfg.enable_weight_tying


def test_seq_len_over_max_rejected():
    with pytest.raises(ValueError):
        _config("e2b", seq_len=MODEL_FLAVORS["e2b"][1] + 1)


@pytest.mark.parametrize("name", [r for r in RECIPES if r != "debugmodel"])
@pytest.mark.parametrize("instruct", [False, True])
def test_recipe_builds(name, instruct):
    import torchtitan_recipes.models.gemma4 as recipes

    cfg = getattr(recipes, f"gemma4_{name}{'_it' if instruct else ''}")(seq_len=256)
    assert cfg.model.max_context_length == 256
    assert cfg.hf_assets_path.endswith(CHECKPOINTS[name] + ("-it" if instruct else ""))


@pytest.mark.parametrize("name", ["debugmodel", "debugmodel_moe"])
def test_debug_recipe_builds(name):
    import torchtitan_recipes.tests.models.gemma4 as recipes

    cfg = getattr(recipes, f"gemma4_{name}")(seq_len=256)
    assert cfg.model.max_context_length == 256


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
def test_tiny_forward_and_roundtrip(flavor):
    torch.manual_seed(0)
    model = _config(flavor, seq_len=64, attn_backend="sdpa").build()
    model.init_states()
    out = model(torch.randint(0, 512, (1, 16)))
    assert out.shape == (1, 16, 512) and torch.isfinite(out).all()
    adapter = Gemma4StateDictAdapter(
        model.config if hasattr(model, "config") else None, None
    )
    sd = model.state_dict()
    back = adapter.from_hf(adapter.to_hf(sd))
    assert set(back) == set(sd)
    for k in sd:
        torch.testing.assert_close(back[k], sd[k])


def _hf_meta(dirname):
    tensors = {}
    for f in glob.glob(os.path.join(ROOT, dirname, "*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                if k.startswith("model.language_model."):
                    tensors[k] = torch.empty(h.get_slice(k).get_shape(), device="meta")
    return tensors


@pytest.mark.parametrize("flavor", sorted(CHECKPOINTS))
def test_key_map_matches_release(flavor):
    if not os.path.isdir(os.path.join(ROOT, CHECKPOINTS[flavor])):
        pytest.skip("checkpoint not available")
    cfg = _config(flavor, seq_len=128)
    with torch.device("meta"):
        model = cfg.build()
    native = {k: v.shape for k, v in model.state_dict().items()}
    hf = _hf_meta(CHECKPOINTS[flavor])
    adapter = Gemma4StateDictAdapter(cfg, None)

    loaded = adapter.from_hf(hf)
    assert set(loaded) == set(native), (
        set(native) - set(loaded),
        set(loaded) - set(native),
    )
    for k, v in loaded.items():
        assert v.shape == native[k], k

    # Back to HF: every emitted key is a real released key with the same shape; the only released keys
    # not emitted are the unused k/v/k_norm on KV-shared layers.
    emitted = adapter.to_hf(
        {k: torch.empty(s, device="meta") for k, s in native.items()}
    )
    assert set(emitted) <= set(hf)
    for k, v in emitted.items():
        assert v.shape == hf[k].shape, k
    for k in set(hf) - set(emitted):
        layer = int(k.split(".")[3])
        assert layer in adapter.kv_shared and k.split(".", 4)[4] in (
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.k_norm.weight",
        ), k
