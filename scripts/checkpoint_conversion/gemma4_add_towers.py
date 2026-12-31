# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Add the vision/audio weights to a text-only Gemma 4 HF export.

A text-only run does not hold the vision/audio encoders, so its HF export lacks
them and the result cannot take images or audio. ``add_towers`` copies those
weights, unchanged, from the HF checkpoint the run started from into the export
directory, so the export has the released checkpoint's full key set.

Run it after training, on the checkpoint the run loaded::

    python -m scripts.checkpoint_conversion.gemma4_add_towers \\
        --source <HF checkpoint the run loaded> --export <exported HF dir>
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os

from safetensors import safe_open
from safetensors.torch import save_file

logger = logging.getLogger(__name__)

# Released vision/audio weights, outside the text model.
TOWER_PREFIXES = (
    "model.vision_tower.",
    "model.audio_tower.",
    "model.embed_vision.",
    "model.embed_audio.",
    "model.vision_embedder.",  # 12B
)
_PROJECTOR = "model.embed_vision.embedding_projection.weight"
_TOWERS_FILE = "model-towers.safetensors"
_INDEX = "model.safetensors.index.json"


def read_towers(source: str) -> dict:
    """The vision/audio tensors stored in the HF checkpoint directory ``source``."""
    towers = {}
    for file in sorted(glob.glob(os.path.join(source, "*.safetensors"))):
        with safe_open(file, framework="pt") as f:
            for key in f.keys():
                if key.startswith(TOWER_PREFIXES):
                    towers[key] = f.get_tensor(key)
    return towers


def add_towers(source: str, export: str, *, dim: int | None = None) -> int:
    """Copy ``source``'s vision/audio weights into the HF export ``export``.

    Args:
        source: HF checkpoint directory the run started from.
        export: Exported HF directory holding the trained text weights.
        dim: If given, the model's hidden size; the vision projector must output it.

    Returns:
        The number of tensors added.

    Raises:
        ValueError: ``source`` has no vision/audio weights, ``export`` already has
            them, or ``source`` is another Gemma 4 size.
    """
    towers = read_towers(source)
    if not towers:
        raise ValueError(f"no vision/audio weights in {source}")
    if read_towers(export):
        raise ValueError(f"{export} already holds vision/audio weights")
    projector = towers.get(_PROJECTOR)
    if dim is not None and projector is not None and projector.shape[0] != dim:
        raise ValueError(
            f"{source} holds a different Gemma 4 size: its vision projector "
            f"outputs {projector.shape[0]}, the model has dim {dim}."
        )
    save_file(towers, os.path.join(export, _TOWERS_FILE), metadata={"format": "pt"})
    index_path = os.path.join(export, _INDEX)
    if os.path.exists(index_path):  # a sharded export: list the new file too
        with open(index_path) as f:
            index = json.load(f)
        index["weight_map"].update(dict.fromkeys(towers, _TOWERS_FILE))
        with open(index_path, "w") as f:
            json.dump(index, f, indent=2)
    logger.info(f"Copied {len(towers)} vision/audio weights from {source}")
    return len(towers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", required=True, help="HF checkpoint the run loaded")
    parser.add_argument("--export", required=True, help="exported HF directory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    # The export's config.json is copied from the source; the hidden size check
    # needs the trained model's, so read it from the source's text config.
    with open(os.path.join(args.source, "config.json")) as f:
        dim = json.load(f)["text_config"]["hidden_size"]
    add_towers(args.source, args.export, dim=dim)


if __name__ == "__main__":
    main()
