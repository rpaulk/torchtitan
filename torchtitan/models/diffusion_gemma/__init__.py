# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native torchtitan DiffusionGemma, on torchtitan.models.gemma4."""

from .flavors import build_model_config, MODEL_FLAVORS
from .model import DiffusionGemmaModel

__all__ = ["DiffusionGemmaModel", "MODEL_FLAVORS", "build_model_config"]
