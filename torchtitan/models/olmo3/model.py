# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OLMo 3: post-norm decoder, QK norm over all heads, mixed sliding/full attention."""

from dataclasses import dataclass, field

import torch
import torch_remat as remat

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.attention import (
    FlexAttentionMetadata,
    GQAttention,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.nn_modules import RMSNorm

from .state_dict_adapter import Olmo3StateDictAdapter


class Olmo3Attention(GQAttention):
    """GQA whose Q and K are RMS-normalized over all heads at once.

    The shared ``qk_norm`` normalizes each head separately, so it is not used.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GQAttention.Config):
        all_heads_q_norm: RMSNorm.Config
        all_heads_k_norm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__(config)
        self.q_norm_all = config.all_heads_q_norm.build()
        self.k_norm_all = config.all_heads_k_norm.build()
        # YaRN multiplies cos and sin by its attention factor, so q.k scales by its square.
        factor = 1.0 if config.rope is None else config.rope.attention_factor()
        self.scaling = self.head_dim**-0.5 * factor * factor

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xq_THK, xk_THK, xv_THV = self.qkv_linear(x_TD)
        remat.recompute_needs_tensor(xq_THK, xk_THK)
        q_shape, k_shape = xq_THK.shape, xk_THK.shape
        xq_THK = self.q_norm_all(xq_THK.flatten(-2)).view(q_shape)
        xk_THK = self.k_norm_all(xk_THK.flatten(-2)).view(k_shape)
        remat.recompute_needs_tensor(xq_THK, xk_THK)
        if self.rope is not None:
            xq_THK, xk_THK = self.rope(xq_THK, xk_THK, positions)

        out_THV = remat.region(
            self.inner_attention,
            self.remat_region_name("inner_attention"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(
            xq_THK,
            xk_THK,
            xv_THV,
            attention_metadata=attention_metadata,
            scale=self.scaling,
            enable_gqa=self.enable_gqa,
        )
        remat.recompute_needs_tensor(out_THV)
        out_THV = out_THV.contiguous()
        return self.wo(out_THV.view(out_THV.shape[0], -1))


class Olmo3TransformerBlock(TransformerBlock):
    """``x + norm(attn(x))`` then ``h + norm(mlp(h))``; there are no pre-norms."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        assert isinstance(config.feed_forward, DenseFeedForward.Config)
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
        attn_out = self.attention(x, attention_metadata, positions)
        remat.recompute_needs_tensor(attn_out)
        h = x + self.attention_norm(attn_out)
        remat.recompute_needs_tensor(h)
        ffn_out = self.feed_forward(h)
        remat.recompute_needs_tensor(ffn_out)
        return h + self.ffn_norm(ffn_out)


class Olmo3Model(Decoder):
    state_dict_adapter_cls = Olmo3StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        dim: int = 4096
        vocab_size: int = 100278
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=["loss", "fused_binary_activation", "rope"]
            )
        )

    def __init__(self, config: Config):
        super().__init__(config)

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> "Olmo3Model":
        if parallelism.tensor_parallel_degree > 1:
            raise NotImplementedError(
                "OLMo 3 normalizes Q and K across all heads, which tensor "
                "parallelism would split. Use FSDP."
            )
        return super().parallelize(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
            local_compile=local_compile,
            activation_remat=activation_remat,
            dump_folder=dump_folder,
        )
