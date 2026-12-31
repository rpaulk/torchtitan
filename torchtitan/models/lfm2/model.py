# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""LFM2 / LFM2.5: a pre-norm decoder mixing GQA layers and short depthwise-conv layers.

The MoE sizes replace most dense feed-forwards with ``MoE``. A conv layer sits in the block's ``attention``
slot. Its causal convolution restarts at every document of a packed batch.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.attention import (
    Attention,
    FlexAttentionMetadata,
    GQAttention,
    InnerAttention,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import Conv1d
from torchtitan.models.common.norm import residual_sum_and_norm
from .state_dict_adapter import Lfm2StateDictAdapter


class CausalDepthwiseConv(InnerAttention):
    """Causal depthwise convolution over packed documents.

    ``out[t] = sum_j w[:, K-1-j] * z[t-j]`` for the lags ``j`` that stay inside
    the document of ``t`` (``j <= positions[t]``). Like ``F.conv1d`` on bf16
    inputs, the sum is accumulated in float32 and rounded once.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()

    def forward(
        self, z_TD: torch.Tensor, weight_D1K: torch.Tensor, positions_T: torch.Tensor
    ) -> torch.Tensor:
        weight_DK = weight_D1K.squeeze(1).float()
        kernel_size = weight_DK.shape[-1]
        z = z_TD.float()
        out = z * weight_DK[:, -1]
        for lag in range(1, kernel_size):
            # The first ``lag`` rows have no predecessor; the padding is zero.
            shifted = F.pad(z, (0, 0, lag, -lag))
            inside = (positions_T >= lag).unsqueeze(-1)
            out = out + torch.where(inside, shifted, 0.0) * weight_DK[:, -1 - lag]
        return out.to(z_TD.dtype)


class Lfm2ShortConv(Attention):
    """``out_proj(C * conv(B * x))`` with ``B, C, x = in_proj(x)``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        # Not an attention layer: ``n_heads`` only satisfies the base config.
        n_heads: int = 1
        in_proj: Linear.Config
        conv: Conv1d.Config
        out_proj: Linear.Config

        def flops(self, positions: torch.Tensor) -> int:
            # All of the layer's work is parameter work, counted by the caller.
            return 0

    def __init__(self, config: Config):
        super().__init__()
        self.in_proj = config.in_proj.build()
        # Holds the parameters only: ``inner_attention`` does the convolution.
        self.conv = config.conv.build()
        self.out_proj = config.out_proj.build()
        self.inner_attention = config.inner_attention.build()

    def forward(
        self,
        x_TD: torch.Tensor,
        positions: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if padding_mask is not None:
            x_TD = x_TD.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        projected = self.in_proj(x_TD)
        # The split and the product read the in_proj output with bare ops.
        remat.recompute_needs_tensor(projected)
        b_TD, c_TD, z_TD = projected.chunk(3, dim=-1)
        conv_TD = self.inner_attention(b_TD * z_TD, self.conv.weight, positions)
        if self.conv.bias is not None:
            conv_TD = conv_TD + self.conv.bias
        return self.out_proj(c_TD * conv_TD)


class Lfm2TransformerBlock(TransformerBlock):
    """``attention`` is either GQA or a short conv; ``attention_norm`` is HF's
    ``operator_norm``."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()
        self.is_conv = isinstance(config.attention, Lfm2ShortConv.Config)
        self.attention: GQAttention | Lfm2ShortConv = config.attention.build()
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
        del aux_loss_denominator
        h = self.attention_norm(x)
        if self.is_conv:
            if positions is None:
                # One unpacked document.
                positions = torch.arange(h.shape[0], device=h.device)
            out = self.attention(h, positions, padding_mask)
        else:
            out = self.attention(h, attention_metadata, positions)
        remat.recompute_needs_tensor(out)
        h, ffn_input = residual_sum_and_norm(x, out, self.ffn_norm)
        ffn_out = self.feed_forward(ffn_input)
        return h + ffn_out


class Lfm2Model(Decoder):
    state_dict_adapter_cls = Lfm2StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 2048
        vocab_size: int = 65536
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=["loss", "rope", "residual_sum_and_norm"]
            )
        )

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> "Lfm2Model":
        check_parallelism(parallelism)
        return super().parallelize(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
            local_compile=local_compile,
            activation_remat=activation_remat,
            dump_folder=dump_folder,
        )


def check_parallelism(parallelism: ParallelismConfig) -> None:
    if parallelism.tensor_parallel_degree > 1:
        raise ValueError("LFM2 has no TP sharding for its conv layers.")
    if parallelism.expert_parallel_degree > 1:
        raise ValueError("LFM2 MoE has no expert parallelism.")
    if parallelism.context_parallel_degree > 1:
        # A conv layer would lose its history at each CP shard boundary.
        raise ValueError("LFM2's causal conv layers have no context parallelism.")
