# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpoint resume and HF export of sharded runs, dense recipes, real weights.

The recipe's ``Trainer`` runs 10 steps in deterministic mode, saving a
checkpoint at step 5 and HF safetensors at the end. A second job starts from a
copy of the step-5 checkpoint. Losses and final weights must be bitwise equal,
and the HF export must map back to the final weights bitwise.

The data is the local ``c4_test`` set. Needs 8 GPUs and the HF weights under
``$GEMMA4_WEIGHTS_DIR``; skipped otherwise. Checkpoints go to ``tmp_path``: give
pytest a ``--basetemp`` with about 500 GiB free for 12B.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

WEIGHTS_DIR = Path(os.environ.get("GEMMA4_WEIGHTS_DIR", "./assets/hf"))
SEQ_LEN = int(os.environ.get("GEMMA4_RESUME_SEQ_LEN", "2048"))
REPO = Path(__file__).parents[5]
_FLAVORS = {"e2b": "gemma-4-E2B", "12b": "gemma-4-12B"}
_LAYOUTS = {"fsdp8": 1, "fsdp4_tp2": 2}  # name -> tensor parallel degree
_NUM_GPUS = 8
_STEPS, _SAVE_STEP = 10, 5


def _digest(tensor: torch.Tensor) -> str:
    return hashlib.sha1(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def _full(tensor: torch.Tensor) -> torch.Tensor:
    """The whole tensor on CPU, in its own dtype. Collective for a DTensor."""
    from torch.distributed.tensor import DTensor

    if isinstance(tensor, DTensor):
        tensor = tensor.full_tensor()
    return tensor.detach().to("cpu", copy=True)


def _run_worker(flavor: str, run_dir: str, tp: int) -> None:
    """One training job; rank 0 saves losses and digests of the final weights."""
    from torchtitan.components.data import ConcatThenSplitPackingConfig
    from torchtitan.components.data.text_datasets import DATASETS
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed import utils as dist_utils
    from torchtitan.models.gemma4 import build_model_config
    from torchtitan_recipes.models import gemma4

    cfg = getattr(gemma4, f"gemma4_{flavor}")(seq_len=SEQ_LEN)
    if tp > 1:
        cfg.parallelism = ParallelismConfig(tensor_parallel_degree=tp)
        cfg.model = build_model_config(
            flavor,
            seq_len=SEQ_LEN,
            parallelism=cfg.parallelism,
            hf_assets_path=str(WEIGHTS_DIR / _FLAVORS[flavor]),
        )
    cfg.hf_assets_path = str(WEIGHTS_DIR / _FLAVORS[flavor])
    cfg.dataloader.dataset = ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"])
    cfg.dump_folder = run_dir
    cfg.validator = None
    cfg.training.steps = _STEPS
    # A short warmup, so the weights move and a lost scheduler state shows.
    cfg.optim.lr_scheduler.warmup_steps = _SAVE_STEP + 2
    cfg.debug.seed = 42
    cfg.debug.deterministic = True
    cfg.checkpointer.interval = _SAVE_STEP
    cfg.checkpointer.last_save_model_only = True
    cfg.checkpointer.last_save_in_hf = True
    # The stored weights are fp32, so the export is lossless.
    cfg.checkpointer.export_dtype = "float32"

    trainer = cfg.build()
    engine = trainer.engine
    losses: dict[int, float] = {}
    forward_backward = engine.forward_backward

    def recording_forward_backward(**kwargs):
        result = forward_backward(**kwargs)
        losses[engine.num_completed_steps + 1] = dist_utils.dist_sum_tensor(
            result.loss.detach().clone(),
            engine.parallelism_context.get_optional_mesh("loss"),
        ).item()
        return result

    engine.forward_backward = recording_forward_backward
    trainer.train()
    assert engine.num_completed_steps == _STEPS

    digests = {}
    # The state dict, so buffers (the layer scalars) are covered too.
    for name, value in engine.model_parts[0].state_dict().items():
        tensor = _full(value)
        digests[name] = (_digest(tensor), tuple(tensor.shape), str(tensor.dtype))
    if torch.distributed.get_rank() == 0:
        torch.save({"losses": losses, "digests": digests}, Path(run_dir) / "result.pt")
    trainer.close()


def _launch(flavor: str, run_dir: Path, tp: int) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO), env.get("PYTHONPATH")])
    )
    env.update(HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    command += [f"--nproc-per-node={_NUM_GPUS}", __file__]
    command += ["--flavor", flavor, "--run-dir", str(run_dir), "--tp", str(tp)]
    # The c4_test data file is relative to the repo root.
    subprocess.run(command, env=env, check=True, timeout=3600, cwd=REPO)
    return torch.load(run_dir / "result.pt")


def _check_export(flavor: str, checkpoint_dir: Path, digests: dict) -> None:
    """The export has the release's text weights (no encoders) and maps back to the final weights."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.gemma4 import build_model_config, Gemma4Model
    from torchtitan.models.gemma4.export_towers import TOWER_PREFIXES

    exports = sorted(checkpoint_dir.glob(f"exports/step-{_STEPS}"))
    assert len(exports) == 1, exports
    exported = {}
    # Top level only: ``sharded/`` holds the per-rank pieces the export was
    # consolidated from.
    for file in exports[0].glob("*.safetensors"):
        exported.update(load_file(file))
    assert exported, f"no safetensors under {exports[0]}"
    config = build_model_config(
        flavor,
        parallelism=ParallelismConfig(),
        seq_len=SEQ_LEN,
        hf_assets_path=str(WEIGHTS_DIR / _FLAVORS[flavor]),
    )
    adapter = Gemma4Model.state_dict_adapter_cls(
        config, str(WEIGHTS_DIR / _FLAVORS[flavor])
    )
    released = {}
    for file in (WEIGHTS_DIR / _FLAVORS[flavor]).glob("*.safetensors"):
        with safe_open(file, framework="pt") as f:
            for key in f.keys():
                # The text-only run has no encoders; export_towers adds them.
                if not key.startswith(TOWER_PREFIXES):
                    released[key] = f.get_slice(key).get_shape()
    for i in adapter.kv_shared:  # stored in the release, unused by the model
        for name in ("k_proj", "v_proj", "k_norm"):
            released.pop(
                f"model.language_model.layers.{i}.self_attn.{name}.weight", None
            )
    # The release omits the layer scalars of a model that never trained them.
    scalars = {key for key in exported if key.endswith(".layer_scalar")}
    assert exported.keys() - scalars == released.keys() - scalars
    bad_shapes = [
        key for key, shape in released.items() if list(exported[key].shape) != shape
    ]
    assert not bad_shapes, bad_shapes[:8]

    native = adapter.from_hf(exported)
    assert native.keys() == digests.keys()
    bad = [
        name
        for name, tensor in native.items()
        if (_digest(tensor), tuple(tensor.shape), str(tensor.dtype)) != digests[name]
    ]
    assert not bad, f"{len(bad)} exported weights differ: {bad[:8]}"


@pytest.mark.multi_gpu
@pytest.mark.parametrize("layout", list(_LAYOUTS))
@pytest.mark.parametrize("flavor", list(_FLAVORS))
def test_resume_and_export(flavor, layout, tmp_path):
    if not (WEIGHTS_DIR / _FLAVORS[flavor]).is_dir():
        pytest.skip(f"no weights in {WEIGHTS_DIR}")
    if torch.cuda.device_count() < _NUM_GPUS:
        pytest.skip(f"needs {_NUM_GPUS} GPUs")

    tp = _LAYOUTS[layout]
    straight_dir, resume_dir = tmp_path / "straight", tmp_path / "resume"
    try:
        straight = _launch(flavor, straight_dir, tp)
        saved = straight_dir / "checkpoint" / f"step-{_SAVE_STEP}"
        assert saved.is_dir(), saved
        # Hard links: a checkpoint is over a hundred GiB and is only read.
        shutil.copytree(
            saved, resume_dir / "checkpoint" / saved.name, copy_function=os.link
        )
        resumed = _launch(flavor, resume_dir, tp)

        print(f"{flavor} {layout} straight: {straight['losses']}")
        print(f"{flavor} {layout} resumed:  {resumed['losses']}")
        assert sorted(straight["losses"]) == list(range(1, _STEPS + 1))
        assert sorted(resumed["losses"]) == list(range(_SAVE_STEP + 1, _STEPS + 1))
        different = {
            step: (straight["losses"][step], loss)
            for step, loss in resumed["losses"].items()
            if straight["losses"][step] != loss
        }
        assert not different, f"losses differ: {different}"
        moved = [
            name
            for name, value in straight["digests"].items()
            if resumed["digests"][name] != value
        ]
        print(
            f"{flavor} {layout}: {len(moved)}/{len(straight['digests'])} "
            "final weights differ"
        )
        assert not moved, f"{len(moved)} final weights differ: {moved[:8]}"
        _check_export(flavor, straight_dir / "checkpoint", straight["digests"])
        print(f"{flavor} {layout}: HF export maps back bitwise")
    finally:
        # Checkpoints are over a hundred GiB.
        shutil.rmtree(straight_dir, ignore_errors=True)
        shutil.rmtree(resume_dir, ignore_errors=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flavor", choices=list(_FLAVORS), required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--tp", type=int, default=1)
    args = parser.parse_args()
    _run_worker(args.flavor, args.run_dir, args.tp)
