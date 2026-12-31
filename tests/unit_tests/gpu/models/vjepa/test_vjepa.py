# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""V-JEPA 2 tests that need a GPU: bfloat16 parity and the trainer."""

import subprocess
import sys

import pytest
import torch

from tests.unit_tests.cpu.models.vjepa.tiny_models import (
    check_forward_matches_reference,
    import_reference,
    TINY,
    write_videos,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs one GPU")


@pytest.fixture(scope="module")
def reference():
    return import_reference()


# bfloat16 needs a GPU: CPU autocast has other dtype rules than CUDA's, which
# decide the precision of the RoPE angles.
def test_forward_matches_reference_bfloat16(reference):
    """Loss and gradients against the reference modules, teacher included."""
    check_forward_matches_reference(reference, "bfloat16")


_TRAIN = """
import sys, torch
from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.models.vjepa.data import VJepaDataLoader
from torchtitan.models.vjepa.masks import MaskConfig
from torchtitan.models.vjepa.flavors import vit_large_config
from torchtitan_recipes.models.vjepa import vjepa2_vitl_continued

data_dir, out_dir, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
config = vjepa2_vitl_continued()
config.model = vit_large_config(**{tiny})
config.hf_assets_path = data_dir
config.dump_folder = out_dir
config.dataloader = VJepaDataLoader.Config(
    data_dir=data_dir, num_frames=4, crop_size=32, patch_size=8, num_workers=1,
    masks=[MaskConfig(num_blocks=2, spatial_scale=(0.2, 0.2))],
)
config.training.num_tokens_per_microbatch_per_dp_rank = 2 * 32
config.training.steps = steps
config.metrics.log_freq = 1
config.checkpointer = CheckpointManager.Config(interval=2, last_save_model_only=False)
config.ema_momentum = (0.5, 0.5)
config.debug.deterministic = True
config.__post_init__()
trainer = config.build()
trainer.train()
model = trainer.engine.model_parts[0]
state = {{k: getattr(v, "full_tensor", lambda v=v: v)() for k, v in model.state_dict().items()}}
torch.save(state, f"{{out_dir}}/state{{steps}}.pt")
trainer.close()
torch.distributed.destroy_process_group()
"""


def test_trainer_updates_teacher_and_resumes(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    write_videos(data)
    script = tmp_path / "train.py"
    script.write_text(_TRAIN.format(tiny=TINY))

    def run(out, steps):
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=1",
            str(script),
            str(data),
            str(tmp_path / out),
            str(steps),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr[-4000:]
        return torch.load(tmp_path / out / f"state{steps}.pt", weights_only=True)

    straight = run("straight", 4)
    run("resumed", 2)
    resumed = run("resumed", 4)  # loads step 2
    for name, value in straight.items():
        torch.testing.assert_close(resumed[name], value, msg=name, rtol=0, atol=0)
    name = "layers.0.attention.qkv.weight"
    assert not torch.equal(
        straight[f"target_encoder.{name}"], straight[f"encoder.{name}"]
    )
