# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any

from .model import VJepa2Model


def vit_large_config(**overrides: Any) -> VJepa2Model.Config:
    """ViT-L/16, 256 px (``configs/train/vitl16``), 16 frames."""
    return VJepa2Model.Config(**overrides)


MODEL_FLAVORS = {"vitl-256": vit_large_config}


def build_model_config(flavor: str, **overrides: Any) -> VJepa2Model.Config:
    return MODEL_FLAVORS[flavor](**overrides)
