# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Released sizes read config.json. Without a checkpoint, tests use the copies
in ``configs/`` (from the google/gemma-4-* releases)."""

from pathlib import Path

from torchtitan.models.gemma4 import flavors, multimodal

_CONFIGS = Path(__file__).parents[3] / "cpu/models/gemma4/configs"
_DIRS = {
    "e2b": "gemma-4-E2B",
    "e4b": "gemma-4-E4B",
    "12b": "gemma-4-12B",
    "26b_a4b": "gemma-4-26B-A4B",
    "31b": "gemma-4-31B",
}
_load = flavors.load_hf_config


def _load_or_copy(flavor, hf_assets_path):
    if hf_assets_path is None or not (Path(hf_assets_path) / "config.json").exists():
        hf_assets_path = str(_CONFIGS / _DIRS[flavor.lower()])
    return _load(flavor, hf_assets_path)


flavors.load_hf_config = multimodal.load_hf_config = _load_or_copy
