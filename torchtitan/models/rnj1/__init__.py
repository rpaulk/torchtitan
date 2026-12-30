# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Essential AI Rnj-1 and Rnj-1.5 (Gemma 3 text architecture)."""

from .flavors import build_model_config, MODEL_FLAVORS
from .model import Rnj1Model

__all__ = ["MODEL_FLAVORS", "Rnj1Model", "build_model_config"]
