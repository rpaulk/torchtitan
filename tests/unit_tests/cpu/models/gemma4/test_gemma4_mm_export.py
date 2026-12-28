# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF export of the vision/audio weights (CPU).

The multimodal model round-trips every key bitwise. A text-only run never holds the encoders, so its
export copies them from the HF checkpoint the run loaded.
"""

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.checkpointer.torch_checkpointing import (
    TorchCheckpointingManager,
)
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.gemma4 import build_model_config
from torchtitan.models.gemma4.mm_state_dict_adapter import (
    Gemma4MultimodalStateDictAdapter,
)
from torchtitan.models.gemma4.multimodal import build_multimodal_config

transformers = pytest.importorskip("transformers")
safetensors = pytest.importorskip("safetensors")
from safetensors.torch import load_file, save_file  # noqa: E402

from .test_gemma4_export import _assert_bitwise  # noqa: E402
from .test_gemma4_mm_model import _released_state, _tiny_pair, REAL  # noqa: E402
from tests.unit_tests.gpu.models.gemma4.test_gemma4_mm_parity import WEIGHTS  # noqa: E402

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
    flavor = "debugmodel" if kind == "edge" else "debugmodel_moe"
    config = build_model_config(
        flavor, parallelism=ParallelismConfig(), attn_backend="sdpa", seq_len=64
    )
    adapter = Gemma4MultimodalStateDictAdapter(
        SimpleNamespace(layers=config.layers, unified=kind == "unified"), None
    )
    model.load_state_dict(adapter.from_hf(source), strict=True, assign=True)
    exported = adapter.to_hf_export(model.state_dict())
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
    rand = lambda *shape: torch.randn(shape, generator=g).to(torch.bfloat16)  # noqa: E731
    state = {
        k: rand(*v.shape) for k, v in adapter.to_hf(model.state_dict()).items()
    }
    if towers:
        state[_PROJECTOR] = rand(cfg.dim, 32)
        state[_TOWER] = rand(32, 48)
        state["model.audio_tower.output_proj.bias"] = rand(24)
        # E2B/E4B clip ranges are scalars.
        state["model.audio_tower.layers.0.feed_forward1.ffw_layer_1.input_max"] = rand()
    path.mkdir()
    save_file(state, path / "model.safetensors")
    return state


def _train_and_export(
    tmp_path: Path, manager_cls, assets: Path, **kwargs
) -> tuple[dict[str, torch.Tensor], torch.nn.Module, Path]:
    cfg = _config()
    model = cfg.build()
    for param in model.parameters():  # buffers such as the RoPE cache stay fp32
        param.data = param.data.to(torch.bfloat16)
    model.init_states()
    folder = tmp_path / "out"
    manager = manager_cls.Config(
        interval=10,
        last_save_in_hf=True,
        export_dtype="bfloat16",
        async_mode="disabled",
        keep_latest_k=0,
        **kwargs,
    ).build(
        model_parts=[model],
        optimizers=None,
        lr_schedulers=None,
        ema=None,
        extra_states={},
        sd_adapter=model.state_dict_adapter_cls(cfg, str(assets)),
        base_folder=str(folder),
    )
    manager.load()
    with torch.no_grad():
        model.tok_embeddings.weight.add_(1)  # "training"
    manager.save(1, last_step=True)
    manager.close()
    exported = {}
    files = sorted(folder.rglob("*.safetensors"))
    assert files
    for file in files:
        if "sharded" not in file.parts:
            exported |= load_file(file)
    return exported, model, files[0].parent


def _check_text(exported, model, source):
    text = {k for k in source if k.startswith(_TEXT)}
    assert text <= set(exported)
    _assert_bitwise(
        exported[_TEXT + "embed_tokens.weight"],
        model.tok_embeddings.weight.detach(),
        "trained embedding",
    )


MANAGERS = [CheckpointManager, TorchCheckpointingManager]


@pytest.mark.parametrize("manager_cls", MANAGERS)
@pytest.mark.parametrize("sharded_index", [False, True])
def test_text_only_export_carries_towers(tmp_path, manager_cls, sharded_index):
    source = _source(tmp_path / "hf", 0)
    if sharded_index:  # an index that only lists the text keys must not drop the rest
        names = [k for k in source if k.startswith(_TEXT)]
        weight_map = {
            k: f"model-0000{1 + i % 2}-of-00002.safetensors"
            for i, k in enumerate(names)
        }
        source_files = {f: {} for f in set(weight_map.values())}
        for k, v in source.items():
            source_files[weight_map.get(k, "model-00002-of-00002.safetensors")][k] = v
        os.remove(tmp_path / "hf" / "model.safetensors")
        for name, tensors in source_files.items():
            save_file(tensors, tmp_path / "hf" / name)
        (tmp_path / "hf" / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map})
        )
    exported, model, _ = _train_and_export(
        tmp_path, manager_cls, tmp_path / "hf", initial_load_in_hf=True
    )
    assert set(exported) == set(source)
    _check_text(exported, model, source)
    for k, v in source.items():
        if not k.startswith(_TEXT):
            _assert_bitwise(exported[k], v, k)


@pytest.mark.parametrize("manager_cls", MANAGERS)
def test_towers_come_from_the_loaded_checkpoint(tmp_path, manager_cls):
    """initial_load_path (e.g. -it weights) wins over hf_assets_path."""
    _source(tmp_path / "assets", 0)
    loaded = _source(tmp_path / "it", 1)
    exported, _, _ = _train_and_export(
        tmp_path,
        manager_cls,
        tmp_path / "assets",
        initial_load_in_hf=True,
        initial_load_path=str(tmp_path / "it"),
    )
    _assert_bitwise(exported[_PROJECTOR], loaded[_PROJECTOR], _PROJECTOR)
    _assert_bitwise(exported[_TOWER], loaded[_TOWER], _TOWER)


@pytest.mark.parametrize("manager_cls", MANAGERS)
def test_no_towers_without_an_hf_load(tmp_path, manager_cls):
    """Weights not started from HF must not get another checkpoint's encoders."""
    _source(tmp_path / "hf", 0)
    exported, _, _ = _train_and_export(tmp_path, manager_cls, tmp_path / "hf")
    assert all(k.startswith(_TEXT) for k in exported)


def test_text_only_source_stays_text_only(tmp_path):
    source = _source(tmp_path / "hf", 0, towers=False)
    exported, _, _ = _train_and_export(
        tmp_path, CheckpointManager, tmp_path / "hf", initial_load_in_hf=True
    )
    assert set(exported) == set(source)


def test_wrong_size_source_raises(tmp_path):
    source = {_PROJECTOR: torch.zeros(_config().dim * 2, 32)}
    save_file(source, tmp_path / "model.safetensors")
    cfg = _config()
    model = cfg.build()
    adapter = model.state_dict_adapter_cls(cfg, str(tmp_path))
    with pytest.raises(ValueError, match="different Gemma 4 size"):
        adapter.to_hf_export(model.state_dict())


@pytest.mark.parametrize("text_only", [False, True], ids=["multimodal", "text_only"])
@pytest.mark.parametrize("flavor", list(REAL))
def test_real_export(flavor, text_only, tmp_path):
    """Released weights: HF load -> model -> HF export -> the released bytes, and
    transformers loads the export. CPU; set GEMMA4_EXPORT_REAL=e2b,31b,... (31B needs
    ~200 GB of RAM and 65 GB under --basetemp)."""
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
