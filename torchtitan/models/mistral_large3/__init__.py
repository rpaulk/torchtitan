# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral Large 3 (675B) text model. Vision is not ported."""

from .flavors import build_model_config, MODEL_FLAVORS
from .model import MistralLarge3Model

__all__ = ["MODEL_FLAVORS", "MistralLarge3Model", "build_model_config"]
