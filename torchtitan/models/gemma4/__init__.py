# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native torchtitan Gemma 4 (layout follows torchtitan.models.muse_glimmer)."""

from . import torch_fixes  # noqa: F401  (applies the fixes on import)
from .flavors import build_model_config, MODEL_FLAVORS
from .model import Gemma4Model

__all__ = ["MODEL_FLAVORS", "Gemma4Model", "build_model_config"]
