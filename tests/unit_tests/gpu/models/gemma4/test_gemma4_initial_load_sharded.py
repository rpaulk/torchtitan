# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The initial HF load into FSDP-sharded params (2 gloo ranks on one GPU) fills every parameter."""

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext

from torchtitan.models.gemma4 import build_model_config, Gemma4Model

safetensors_torch = pytest.importorskip("safetensors.torch")


def _config(flavor: str):
    return build_model_config(
        flavor, parallelism=ParallelismConfig(), attn_backend="sdpa", seq_len=64
    )


def _load_on_rank(rank: int, flavor: str, path: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{path}/rendezvous", rank=rank, world_size=2
    )
    try:
        parallelism = ParallelismConfig()
        context = ParallelismContext(
            dp_replicate=1,
            dp_shard=2,
            cp=1,
            tp=1,
            pp=1,
            ep=1,
            world_size=2,
            enable_sequence_parallel=False,
        )
        context.build_mesh()
        cfg = _config(flavor)
        # The way TrainingEngine builds it: meta, FSDP, then materialize.
        with context.activate_spmd(), torch.device("meta"):
            model = cfg.build()
        model.parallelize(
            parallelism_context=context,
            precision=PrecisionConfig(dtype="float32", param_dtype="float32"),
            parallelism=parallelism,
            local_compile=LocalCompileConfig(),
            activation_remat=None,
            dump_folder=path,
        )
        with context.activate_spmd():
            model.to_empty(device="cuda")
            torch.manual_seed(1)  # differ from the saved weights
            model.init_states()
        adapter = Gemma4Model.state_dict_adapter_cls(cfg, path)

        manager = CheckpointManager.Config(
            initial_load_in_hf=True, load_only=True, keep_latest_k=0
        ).build(
            model_parts=[model],
            optimizers=None,
            lr_schedulers=None,
            ema=None,
            extra_states={},
            sd_adapter=adapter,
            base_folder=f"{path}/out",
        )
        assert manager.load()

        expected = adapter.from_hf(
            safetensors_torch.load_file(f"{path}/model.safetensors")
        )
        state = model.state_dict()
        wrong = []
        for key, value in expected.items():
            loaded = state[key]
            if isinstance(loaded, DTensor):
                loaded = loaded.full_tensor()
            if not torch.equal(loaded.cpu(), value):
                wrong.append(key)
        assert not wrong, f"{len(wrong)} of {len(expected)} not loaded: {wrong[:4]}"

        # The export direction sees the same sharded params.
        exported = adapter.to_hf(model.state_dict())
        saved = safetensors_torch.load_file(f"{path}/model.safetensors")
        for key, value in saved.items():
            got = exported[key]
            if isinstance(got, DTensor):
                got = got.full_tensor()
            assert torch.equal(got.cpu(), value), f"exported {key} differs"
    finally:
        dist.destroy_process_group()


@pytest.mark.multi_gpu
@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
def test_sharded_initial_load(flavor, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("FSDP requires a GPU")
    torch.manual_seed(0)
    cfg = _config(flavor)
    model = cfg.build()
    model.init_states()
    adapter = Gemma4Model.state_dict_adapter_cls(cfg, None)
    safetensors_torch.save_file(
        {k: v.clone() for k, v in adapter.to_hf(model.state_dict()).items()},
        tmp_path / "model.safetensors",
    )
    torch.multiprocessing.spawn(
        _load_on_rank, args=(flavor, str(tmp_path)), nprocs=2
    )
