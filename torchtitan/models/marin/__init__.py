# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Stanford Marin 8B and 32B."""

from .flavors import build_model_config, MODEL_FLAVORS

__all__ = ["MODEL_FLAVORS", "build_model_config"]
