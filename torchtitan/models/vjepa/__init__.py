# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""V-JEPA 2 continued pretraining. See README.md."""

from .flavors import build_model_config, MODEL_FLAVORS, vit_large_config
from .model import VJepa2Model

__all__ = ["VJepa2Model", "MODEL_FLAVORS", "build_model_config", "vit_large_config"]
