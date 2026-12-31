# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF export of the vision/audio weights: multimodal round-trip and ``add_towers`` for text-only runs."""

import json
import os
import shutil
from pathlib import Path

import pytest
import torch
from scripts.checkpoint_conversion.gemma4_add_towers import add_towers

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.gemma4 import build_model_config
from torchtitan.models.gemma4.mm_state_dict_adapter import (
    Gemma4MultimodalStateDictAdapter,
)
from torchtitan.models.gemma4.multimodal import build_multimodal_config

transformers = pytest.importorskip("transformers")
safetensors = pytest.importorskip("safetensors")
from safetensors.torch import load_file, save_file  # noqa: E402

from tests.unit_tests.gpu.models.gemma4.test_gemma4_mm_model import REAL  # noqa: E402
from tests.unit_tests.gpu.models.gemma4.test_gemma4_mm_parity import (  # noqa: E402
    WEIGHTS,
)

from .test_gemma4_export import _assert_bitwise  # noqa: E402
from .test_gemma4_mm_model import _released_state, _tiny_pair  # noqa: E402

_TEXT = "model.language_model."
_PROJECTOR = "model.embed_vision.embedding_projection.weight"
_TOWER = "model.vision_tower.patch_embedder.input_proj.weight"


@pytest.mark.parametrize("kind", ["edge", "bidirectional", "unified"])
def test_multimodal_roundtrip_bitwise(kind):
    model, ref = _tiny_pair(kind)
    g = torch.Generator().manual_seed(0)
    source = {
        k: torch.randn(v.shape, generator=g).to(torch.bfloat16)
        for k, v in _released_state(ref, kind).items()
    }
    adapter = Gemma4MultimodalStateDictAdapter(model.config, None)
    model.load_state_dict(adapter.from_hf(source), strict=True, assign=True)
    exported = adapter.to_hf(model.state_dict())
    assert set(exported) == set(source)
    for k, v in source.items():
        _assert_bitwise(exported[k], v, k)


def _config():
    return build_model_config(
        "debugmodel",
        parallelism=ParallelismConfig(),
        attn_backend="sdpa",
        seq_len=64,
    )


def _source(path: Path, seed: int, *, towers: bool = True) -> dict[str, torch.Tensor]:
    """A released-style checkpoint directory for the debug model."""
    cfg = _config()
    model = cfg.build()
    model.init_states()
    adapter = model.state_dict_adapter_cls(cfg, None)
    g = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(shape, generator=g).to(
        torch.bfloat16
    )  # noqa: E731
    state = {k: rand(*v.shape) for k, v in adapter.to_hf(model.state_dict()).items()}
    if towers:
        state[_PROJECTOR] = rand(cfg.dim, 32)
        state[_TOWER] = rand(32, 48)
        state["model.audio_tower.output_proj.bias"] = rand(24)
        # E2B/E4B clip ranges are scalars.
        state["model.audio_tower.layers.0.feed_forward1.ffw_layer_1.input_max"] = rand()
    path.mkdir()
    save_file(state, path / "model.safetensors")
    return state


def _text_export(tmp_path: Path, source: Path, *, sharded_index: bool = False):
    """The HF export of a text-only run that loaded ``source``, before towers."""
    cfg = _config()
    model = cfg.build()
    for param in model.parameters():  # buffers such as the RoPE cache stay fp32
        param.data = param.data.to(torch.bfloat16)
    model.init_states()
    adapter = model.state_dict_adapter_cls(cfg, str(source))
    export = tmp_path / "export"
    export.mkdir()
    text = adapter.to_hf(model.state_dict())
    save_file(text, export / "model.safetensors")
    if sharded_index:
        (export / "model.safetensors.index.json").write_text(
            json.dumps(
                {"metadata": {}, "weight_map": dict.fromkeys(text, "model.safetensors")}
            )
        )
    return export, text


def _exported(export: Path) -> dict[str, torch.Tensor]:
    out = {}
    for file in sorted(export.glob("*.safetensors")):
        out |= load_file(file)
    return out


@pytest.mark.parametrize("sharded_index", [False, True])
def test_text_only_export_gets_towers(tmp_path, sharded_index):
    source = _source(tmp_path / "hf", 0)
    export, text = _text_export(tmp_path, tmp_path / "hf", sharded_index=sharded_index)
    added = add_towers(str(tmp_path / "hf"), str(export), dim=_config().dim)
    exported = _exported(export)
    assert added == len(source) - len([k for k in source if k.startswith(_TEXT)])
    assert set(exported) == set(text) | {k for k in source if not k.startswith(_TEXT)}
    for k, v in source.items():
        if not k.startswith(_TEXT):
            _assert_bitwise(exported[k], v, k)
    if sharded_index:  # the index must list the new file or readers drop the towers
        weight_map = json.loads((export / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        assert set(weight_map) == set(exported)


def test_text_only_source_raises(tmp_path):
    _source(tmp_path / "hf", 0, towers=False)
    export, text = _text_export(tmp_path, tmp_path / "hf")
    with pytest.raises(ValueError, match="no vision/audio weights"):
        add_towers(str(tmp_path / "hf"), str(export))
    assert set(_exported(export)) == set(text)


def test_export_with_towers_raises(tmp_path):
    _source(tmp_path / "hf", 0)
    export, _ = _text_export(tmp_path, tmp_path / "hf")
    add_towers(str(tmp_path / "hf"), str(export), dim=_config().dim)
    with pytest.raises(ValueError, match="already holds"):
        add_towers(str(tmp_path / "hf"), str(export), dim=_config().dim)


def test_wrong_size_source_raises(tmp_path):
    save_file(
        {_PROJECTOR: torch.zeros(_config().dim * 2, 32)},
        tmp_path / "model.safetensors",
    )
    export = tmp_path / "export"
    export.mkdir()
    with pytest.raises(ValueError, match="different Gemma 4 size"):
        add_towers(str(tmp_path), str(export), dim=_config().dim)


@pytest.mark.parametrize("text_only", [False, True], ids=["multimodal", "text_only"])
@pytest.mark.parametrize("flavor", list(REAL))
def test_real_export(flavor, text_only, tmp_path):
    """Released weights: HF load -> model -> HF export (+ add_towers when text-only)
    -> the released bytes, and transformers loads the export. CPU; set
    GEMMA4_EXPORT_REAL=e2b,31b,... (31B needs ~200 GB of RAM and 65 GB under --basetemp)."""
    source = WEIGHTS / REAL[flavor]
    if flavor not in os.environ.get("GEMMA4_EXPORT_REAL", "").split(","):
        pytest.skip("set GEMMA4_EXPORT_REAL to run")
    build = build_model_config if text_only else build_multimodal_config
    kwargs = dict(parallelism=ParallelismConfig(), seq_len=64)
    if text_only:
        kwargs["attn_backend"] = "sdpa"
    cfg = build(flavor, **kwargs)
    with torch.device("meta"):
        model = cfg.build()
    model.to(torch.bfloat16)
    model.to_empty(device="cpu")
    model.init_states()
    manager = CheckpointManager.Config(
        initial_load_in_hf=True,
        initial_load_path=str(source),
        last_save_in_hf=True,
        export_dtype="bfloat16",
        async_mode="disabled",
        interval=10,
        keep_latest_k=0,
    ).build(
        model_parts=[model],
        optimizers=None,
        lr_schedulers=None,
        ema=None,
        extra_states={},
        sd_adapter=model.state_dict_adapter_cls(cfg, str(source)),
        base_folder=str(tmp_path / "out"),
    )
    assert manager.load()
    manager.save(1, last_step=True)
    manager.close()

    (export,) = {
        f.parent
        for f in (tmp_path / "out").rglob("*.safetensors")
        if "sharded" not in f.parts
    }
    if text_only:
        assert add_towers(str(source), str(export), dim=cfg.dim) > 0
    released = _open_all(source)
    written = _open_all(export)
    # E2B/E4B store k/v weights for KV-shared layers that neither model has.
    unused = {
        f"{_TEXT}layers.{i}.self_attn.{name}.weight"
        for i in model.state_dict_adapter_cls(cfg, None).kv_shared
        for name in ("k_proj", "v_proj", "k_norm")
    }
    assert set(written) == set(released) - unused
    for key, handle in written.items():
        _assert_bitwise(handle.get_tensor(key), released[key].get_tensor(key), key)

    shutil.copy(source / "config.json", export / "config.json")
    _name_for_transformers(export)
    _, info = transformers.AutoModelForImageTextToText.from_pretrained(
        export, dtype=torch.bfloat16, output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    assert not info["mismatched_keys"], info
    shutil.rmtree(tmp_path / "out")


def _name_for_transformers(export: Path) -> None:
    """The export has no shard index, and transformers needs one (or model.safetensors)."""
    files = sorted(export.glob("*.safetensors"))
    if len(files) == 1:
        files[0].rename(export / "model.safetensors")
        return
    names = {}
    for file in files:
        with safetensors.safe_open(file, framework="pt") as f:
            names |= {key: file.name for key in f.keys()}
    (export / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": names})
    )


def _open_all(path: Path) -> dict:
    """key -> the open safetensors file holding it."""
    out = {}
    for file in sorted(path.glob("*.safetensors")):
        handle = safetensors.safe_open(file, framework="pt")
        out |= {key: handle for key in handle.keys()}
    return out
