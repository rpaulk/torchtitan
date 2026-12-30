# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EXAONE 4: a GQA + QK-norm decoder that normalizes each sub-layer's output.

There is no norm on the sub-layer inputs: ``h = x + norm(attn(x))`` and
``h + norm(ffn(h))``. The norm and the rotation are computed in the dtypes HF
``modeling_exaone4`` uses, which match HF Arcee's (reused from ``afm``).
"""

from dataclasses import dataclass, field

import torch
import torch_remat as remat

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.afm.model import AFMRoPE
from torchtitan.models.common.attention import (
    FlexAttentionMetadata,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.multimodal import MultimodalModel
from torchtitan.models.common.rope import Llama3ScalingConfig

from .multimodal import PlainPositionMultimodalModel
from .state_dict_adapter import Exaone4StateDictAdapter
from .vision_encoder import WindowedVisionEncoder


class Exaone4RoPE(AFMRoPE):
    """Default or Llama 3 frequencies, rotating in the query's dtype as HF does."""

    @dataclass(kw_only=True, slots=True)
    class Config(AFMRoPE.Config):
        llama3: Llama3ScalingConfig | None = None

        def inv_freq(self) -> torch.Tensor:
            if self.llama3 is None:
                return AFMRoPE.Config.inv_freq(self)
            with torch.device("cpu"):
                return self.llama3.inv_freq(self.dim, self.theta)


class Exaone4TransformerBlock(TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        """``attention_norm`` and ``ffn_norm`` apply to the sub-layer outputs."""

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()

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
        remat.recompute_needs_tensor(x)
        attn_out = self.attention(x, attention_metadata, positions)
        remat.recompute_needs_tensor(attn_out)
        h = x + self.attention_norm(attn_out)
        remat.recompute_needs_tensor(h)
        ffn_out = self.feed_forward(h)
        remat.recompute_needs_tensor(ffn_out)
        return h + self.ffn_norm(ffn_out)


class Exaone4Model(Decoder):
    state_dict_adapter_cls = Exaone4StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 2048
        vocab_size: int = 102400
        # The HF checkpoint nests the decoder under ``model.language_model``.
        multimodal: bool = False
        # "rope" is left out: compiled bf16 math can round differently from HF's.
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(regions=["loss"])
        )

    def __init__(self, config: Config):
        super().__init__(config)


class Exaone4MultimodalModel(PlainPositionMultimodalModel, Exaone4Model):
    """EXAONE 4.5 with its vision tower."""

    @dataclass(kw_only=True, slots=True)
    class Config(Exaone4Model.Config, MultimodalModel.Config):
        vision_encoder: WindowedVisionEncoder.Config

    def __init__(self, config: Config):
        super().__init__(config)
        self.vision_encoder = config.vision_encoder.build()
