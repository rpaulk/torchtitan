# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 4 configs, recipes and HF key mapping (released checkpoints optional, under ./assets/hf)."""

import glob
import os

import pytest
import torch
from safetensors import safe_open

from torchtitan.config.parallelism import ParallelismConfig

from torchtitan.models.gemma4 import build_model_config, MODEL_FLAVORS
from torchtitan.models.gemma4.state_dict_adapter import Gemma4StateDictAdapter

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
        _config("e2b", seq_len=131072 + 1)  # e2b maximum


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
    assert (
        out.shape == (1, 16, model.tok_embeddings.num_embeddings)
        and torch.isfinite(out).all()
    )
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


@pytest.mark.parametrize("name", ["gemma4_debugmodel", "gemma4_debugmodel_moe"])
def test_debug_recipe_vocab_covers_tokenizer(name):
    """A token id past the embedding table crashes the GPU with no useful error."""
    import torchtitan_recipes.tests.models.gemma4 as recipes
    from torchtitan.components.tokenizer import HuggingFaceTokenizer

    cfg = getattr(recipes, name)()
    tokenizer = HuggingFaceTokenizer(tokenizer_path=cfg.hf_assets_path)
    assert cfg.model.vocab_size >= tokenizer.get_vocab_size()


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
@pytest.mark.parametrize("backend", ["flex", "sdpa"])
def test_every_layer_uses_the_backend(flavor, backend):
    from torchtitan.models.common.attention import (
        FlexInnerAttention,
        SlidingWindowFlexInnerAttention,
    )
    from torchtitan.models.gemma4.model import Gemma4SDPAInnerAttention

    cfg = _config(flavor, attn_backend=backend)
    kinds = {
        layer.attention.layer_type: type(layer.attention.inner_attention)
        for layer in cfg.layers
    }
    expected = {
        "flex": {
            "global": FlexInnerAttention.Config,
            "sliding": SlidingWindowFlexInnerAttention.Config,
        },
        "sdpa": dict.fromkeys(("global", "sliding"), Gemma4SDPAInnerAttention.Config),
    }[backend]
    assert kinds == expected


def _count_tensor_bools(monkeypatch) -> list:
    """Record every ``bool(tensor)``: on a GPU each one is a host sync."""
    calls = []
    original = torch.Tensor.__bool__

    def counting(tensor):
        calls.append(1)
        return original(tensor)

    monkeypatch.setattr(torch.Tensor, "__bool__", counting)
    return calls


@pytest.mark.parametrize("documents", [1, 3])
def test_single_document_check_runs_once_per_batch(documents, monkeypatch):
    model = _config("debugmodel", seq_len=64, attn_backend="sdpa").build()
    positions = torch.arange(24 // documents).repeat(documents)
    calls = _count_tensor_bools(monkeypatch)

    metadata = model._get_attention_metadata(positions)

    assert len(calls) == 1
    (metadata,) = metadata.values()
    if documents == 1:
        assert metadata.document_ids is None
    else:
        assert metadata.document_ids.unique().tolist() == [1, 2, 3]


@pytest.mark.parametrize("window", [None, 8])
@pytest.mark.parametrize("documents", [1, 3])
def test_sdpa_attention_forward_does_not_sync(window, documents, monkeypatch):
    from torchtitan.models.gemma4.model import Gemma4SDPAInnerAttention

    config = Gemma4SDPAInnerAttention.Config(sliding_window_size=window)
    attention = config.build()
    T, length = 24, 24 // documents
    positions = torch.arange(length).repeat(documents)
    metadata = config.build_attention_metadata(positions)
    q, k, v = torch.randn(3, T, 2, 4, generator=torch.Generator().manual_seed(0))
    calls = _count_tensor_bools(monkeypatch)

    out = attention(q, k, v, attention_metadata=metadata)

    assert not calls
    idx = torch.arange(T)
    mask = (idx[:, None] >= idx[None, :]) & (
        idx[:, None] // length == idx[None, :] // length
    )
    if window is not None:
        mask &= idx[:, None] - idx[None, :] < window
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=mask
    ).transpose(0, 1)
    torch.testing.assert_close(out, expected)
