# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Loss and feature spread on fixed held-out clips and masks, on one GPU.

    python -m scripts.vjepa.evaluate data_dir checkpoint [checkpoint ...]

A checkpoint is a torchtitan DCP directory (a step or converted weights).
"""

import sys

import torch
import torch.distributed.checkpoint as dcp

from torchtitan.models.vjepa.data import VJepaDataLoader
from torchtitan.models.vjepa.flavors import vit_large_config
from torchtitan.models.vjepa.loss import VJepaLoss

NUM_BATCHES = 8
BATCH_SIZE = 8


def load_model_state(path: str, state: dict[str, torch.Tensor]) -> None:
    """Fill ``state`` from a DCP checkpoint, skipping optimizer and other state."""
    dcp.load(state, checkpoint_id=path)


@torch.no_grad()
def main() -> None:
    data_dir, checkpoints = sys.argv[1], sys.argv[2:]
    device = torch.device("cuda")
    loader = VJepaDataLoader.Config(data_dir=data_dir, seed=1234).build(
        dp_world_size=1,
        dp_rank=0,
        max_context_length=2048,
        num_tokens_per_microbatch=BATCH_SIZE * 2048,
    )
    batches = [loader.batch(step) for step in range(NUM_BATCHES)]
    loss_fn = VJepaLoss.Config().build()
    with torch.device(device):
        model = vit_large_config().build()
    model.init_states()
    for path in checkpoints:
        state = model.state_dict()
        load_model_state(path, state)
        model.load_state_dict(state)
        totals: dict[str, float] = {}
        for batch in batches:
            out = model(
                batch.input.to(device),
                [m.to(device) for m in batch.masks_enc],
                [m.to(device) for m in batch.masks_pred],
            )
            loss, metrics = loss_fn(out)
            for key, value in {"loss": loss, **metrics}.items():
                totals[key] = totals.get(key, 0.0) + value.item() / NUM_BATCHES
        print(path, " ".join(f"{k}={v:.5f}" for k, v in totals.items()))
    loader.close()


if __name__ == "__main__":
    main()
