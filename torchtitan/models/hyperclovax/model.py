# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HyperCLOVA X: Granite's scaled pre-norm decoder with optional post-norms.

As Granite, it scales the embeddings, the attention scores and both residual
branches (those parts are reused). It differs in that each sub-layer output is
normalized again (``use_post_norm``), logits are *multiplied* by
``logits_scaling``, and the norm and the rotation run in HF's dtypes.
"""

from dataclasses import dataclass, field

import torch
import torch_remat as remat

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.attention import (
    FlexAttentionMetadata,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.multimodal import MultimodalModel
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.exaone4.multimodal import PlainPositionMultimodalModel
from torchtitan.models.exaone4.vision_encoder import WindowedVisionEncoder
from .state_dict_adapter import HyperCLOVAXStateDictAdapter


class HyperCLOVAXLMHead(Linear):
    """``lm_head`` whose output is multiplied by ``logits_scaling``.

    Scaling here, not in the model's forward, also covers chunked loss.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        logits_scaling: float = 1.0

    def __init__(self, config: Config):
        super().__init__(config)
        self.logits_scaling = config.logits_scaling

    # pyrefly: ignore [bad-param-name-override]
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) * self.logits_scaling


class HyperCLOVAXTransformerBlock(TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        attention_post_norm: RMSNorm.Config | None = None
        ffn_post_norm: RMSNorm.Config | None = None
        residual_multiplier: float = 1.0

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.attention_post_norm = (
            None
            if config.attention_post_norm is None
            else config.attention_post_norm.build()
        )
        self.ffn_post_norm = (
            None if config.ffn_post_norm is None else config.ffn_post_norm.build()
        )
        self.residual_multiplier = config.residual_multiplier

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ):
        del aux_loss_denominator, padding_mask
        attn_out = self.attention(self.attention_norm(x), attention_metadata, positions)
        remat.recompute_needs_tensor(attn_out)
        if self.attention_post_norm is not None:
            attn_out = self.attention_post_norm(attn_out)
        h = x + attn_out * self.residual_multiplier
        remat.recompute_needs_tensor(h)
        ffn_out = self.feed_forward(self.ffn_norm(h))
        remat.recompute_needs_tensor(ffn_out)
        if self.ffn_post_norm is not None:
            ffn_out = self.ffn_post_norm(ffn_out)
        return h + ffn_out * self.residual_multiplier


class HyperCLOVAXModel(Decoder):
    state_dict_adapter_cls = HyperCLOVAXStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 6144
        vocab_size: int = 110592
        # The HF checkpoint nests the decoder under ``model.language_model``.
        multimodal: bool = False
        # "rope" is left out: compiled bf16 math can round differently from HF's.
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(regions=["loss"])
        )

    def __init__(self, config: Config):
        super().__init__(config)


class HyperCLOVAXMultimodalModel(PlainPositionMultimodalModel, HyperCLOVAXModel):
    """HyperCLOVA X Think 32B with its vision tower and projector."""

    @dataclass(kw_only=True, slots=True)
    class Config(HyperCLOVAXModel.Config, MultimodalModel.Config):
        vision_encoder: WindowedVisionEncoder.Config

    def __init__(self, config: Config):
        super().__init__(config)
        self.vision_encoder = config.vision_encoder.build()
