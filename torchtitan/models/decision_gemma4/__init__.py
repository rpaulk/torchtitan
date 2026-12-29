# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Typed-decision (Jev-style) model on Gemma 4 26B-A4B. See README.md."""

from torchtitan.models.decision_gemma4.model import (
    decision_model_config,
    DecisionHead,
    Gemma4SlotModel,
)

__all__ = ["DecisionHead", "Gemma4SlotModel", "decision_model_config"]
