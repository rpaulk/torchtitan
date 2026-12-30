# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Image and video inputs for EXAONE 4.5 and HyperCLOVA X.

Placeholder tokens are replaced by vision features and the decoder keeps plain
1D positions, as HF does. The packed-batch handling is Qwen3.5's, whose 3D
positions are simply absent here.
"""

from torchtitan.models.common.multimodal import MultimodalModel
from torchtitan.models.qwen3_5.model import Qwen35MultimodalModel

__all__ = ["PlainPositionMultimodalModel"]


class PlainPositionMultimodalModel(MultimodalModel):
    """Mix in before a ``Decoder``; the config adds ``vision_encoder``."""

    multimodal_encoder_fqns = ("vision_encoder",)
    pipeline_first_stage_module_fqns = ("vision_encoder",)

    preprocess_inputs = Qwen35MultimodalModel.preprocess_inputs
    get_vision_embeds = Qwen35MultimodalModel.get_vision_embeds
    _prepare_multimodal_embeds = Qwen35MultimodalModel._prepare_multimodal_embeds
    forward = Qwen35MultimodalModel.forward
