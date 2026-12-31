# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native torchtitan Gemma 3 (text; images in ``.multimodal``)."""

from .flavors import build_model_config, MODEL_FLAVORS
from .model import Gemma3Model

__all__ = ["MODEL_FLAVORS", "Gemma3Model", "build_model_config"]
