# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Arcee AFM (HF ``model_type: arcee``)."""

from .flavors import build_model_config, MODEL_FLAVORS
from .model import AFMModel

__all__ = ["AFMModel", "MODEL_FLAVORS", "build_model_config"]
