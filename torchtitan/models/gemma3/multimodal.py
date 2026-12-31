# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 3 with images: HF ``Gemma3ForConditionalGeneration`` (SigLIP tower).

``tokens`` carry one placeholder id per image soft token (256 per image); the
pooled, projected image features overwrite their embeddings. The tokens of one
image attend to each other in both directions, in every layer. ``pixel_values``
``[N, 3, 896, 896]`` is what the HF processor emits.

Forward/backward only: one device, no tensor/sequence parallelism, SDPA with a
dense [T, T] mask. Not wired into the data pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.module import Module
from torchtitan.models.common.multimodal import MultimodalModel
from torchtitan.models.gemma4.mm_layers import Conv2d, LayerNorm, linear
from torchtitan.models.gemma4.multimodal import (
    Gemma4MultimodalSDPAInnerAttention,
    image_block_ids,
)

from .flavors import build_model_config, load_hf_config
from .model import Gemma3Model
from .state_dict_adapter import Gemma3MultimodalStateDictAdapter


class _Attention(Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.q_proj = linear(dim, dim, bias=True)
        self.k_proj = linear(dim, dim, bias=True)
        self.v_proj = linear(dim, dim, bias=True)
        self.out_proj = linear(dim, dim, bias=True)

    def forward(self, x_BND: torch.Tensor) -> torch.Tensor:
        def heads(y: torch.Tensor) -> torch.Tensor:
            return y.view(*y.shape[:2], self.n_heads, -1).transpose(1, 2)

        q = heads(self.q_proj(x_BND))
        out = F.scaled_dot_product_attention(
            q,
            heads(self.k_proj(x_BND)),
            heads(self.v_proj(x_BND)),
            scale=q.shape[-1] ** -0.5,
        )
        return self.out_proj(out.transpose(1, 2).reshape(x_BND.shape))


class _MLP(Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = linear(dim, hidden_dim, bias=True)
        self.fc2 = linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class _Layer(Module):
    def __init__(self, dim: int, hidden_dim: int, n_heads: int, eps: float):
        super().__init__()
        self.layer_norm1 = LayerNorm(dim, eps=eps)
        self.self_attn = _Attention(dim, n_heads)
        self.layer_norm2 = LayerNorm(dim, eps=eps)
        self.mlp = _MLP(dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class SiglipVisionEncoder(Module):
    """HF SiglipVisionModel without the pooling head."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        hidden_dim: int
        n_layers: int
        n_heads: int
        patch_size: int
        image_size: int
        norm_eps: float = 1e-6
        num_channels: int = 3

    def __init__(self, config: Config):
        super().__init__()
        self.patch_embedding = Conv2d(
            config.num_channels,
            config.dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )
        n_patches = (config.image_size // config.patch_size) ** 2
        self.position_embedding = nn.Parameter(torch.empty(n_patches, config.dim))
        self.layers = nn.ModuleList(
            _Layer(config.dim, config.hidden_dim, config.n_heads, config.norm_eps)
            for _ in range(config.n_layers)
        )
        self.post_layernorm = LayerNorm(config.dim, eps=config.norm_eps)

    def _init_self_parameters(
        self, *, buffer_device: torch.device | None = None
    ) -> None:
        nn.init.normal_(
            self.position_embedding, std=self.position_embedding.shape[1] ** -0.5
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """``[images, patches, dim]``."""
        x = self.patch_embedding(pixel_values.to(self.patch_embedding.weight.dtype))
        x = x.flatten(2).transpose(1, 2) + self.position_embedding
        for layer in self.layers:
            x = layer(x)
        return self.post_layernorm(x)


class _SoftEmbNorm(Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        out = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)


class Gemma3Projector(Module):
    """HF Gemma3MultiModalProjector: average-pool the patch grid, norm, project."""

    def __init__(
        self,
        vision_dim: int,
        dim: int,
        *,
        patches_per_side: int,
        tokens_per_side: int,
        eps: float,
    ):
        super().__init__()
        self.patches_per_side = patches_per_side
        self.kernel = patches_per_side // tokens_per_side
        self.mm_input_projection_weight = nn.Parameter(torch.zeros(vision_dim, dim))
        self.mm_soft_emb_norm = _SoftEmbNorm(vision_dim, eps)

    def _init_self_parameters(
        self, *, buffer_device: torch.device | None = None
    ) -> None:
        nn.init.zeros_(self.mm_input_projection_weight)

    def forward(self, x_BND: torch.Tensor) -> torch.Tensor:
        side = self.patches_per_side
        grid = x_BND.transpose(1, 2).reshape(x_BND.shape[0], -1, side, side)
        pooled = F.avg_pool2d(grid.contiguous(), self.kernel, self.kernel)
        pooled = pooled.flatten(2).transpose(1, 2)
        out = torch.matmul(
            self.mm_soft_emb_norm(pooled), self.mm_input_projection_weight
        )
        return out.type_as(x_BND)


class Gemma3MultimodalModel(Gemma3Model, MultimodalModel):
    state_dict_adapter_cls = Gemma3MultimodalStateDictAdapter
    multimodal_encoder_fqns = ("vision_encoder",)

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma3Model.Config, MultimodalModel.Config):
        vision_encoder: SiglipVisionEncoder.Config
        image_token_id: int
        tokens_per_image: int

    def __init__(self, config: Config):
        super().__init__(config)
        vision = config.vision_encoder
        self.image_token_id = config.image_token_id
        self.vision_encoder = vision.build()
        self.vision_projector = Gemma3Projector(
            vision.dim,
            config.dim,
            patches_per_side=vision.image_size // vision.patch_size,
            tokens_per_side=int(config.tokens_per_image**0.5),
            eps=vision.norm_eps,
        )

    # pyrefly: ignore [bad-override]
    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: Any = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del aux_loss_denominators
        tokens_T = self._flatten_tokens(tokens)
        if positions is None:
            positions = torch.arange(tokens_T.shape[0], device=tokens_T.device)
        positions = positions.reshape(-1)
        image = tokens_T == self.image_token_id
        h = self._embed_tokens(tokens_T)
        if pixel_values is not None:
            features = self.vision_projector(self.vision_encoder(pixel_values))
            features = features.reshape(-1, features.shape[-1])
            if int(image.sum()) != features.shape[0]:
                raise ValueError(
                    f"{features.shape[0]} image features for {int(image.sum())} "
                    "placeholder tokens"
                )
            h = h.masked_scatter(image.unsqueeze(-1), features.to(h.dtype))
        elif image.any():
            raise ValueError("image placeholders without pixel_values")
        if attention_metadata is None:
            documents = torch.cumsum((positions == 0).int(), dim=0)
            blocks = image_block_ids(image, documents)
            attention_metadata = {
                Gemma4MultimodalSDPAInnerAttention: torch.stack(
                    [documents, blocks.to(documents.dtype)]
                )
            }
        return self._decode(
            h,
            None,
            positions,
            attention_metadata,
            padding_mask=padding_mask,
            batched=tokens.dim() == 2,
        )


def build_multimodal_config(
    flavor: str,
    *,
    hf_assets_path: str | None = None,
    seq_len: int | None = None,
    parallelism: ParallelismConfig | None = None,
    text_config: Gemma3Model.Config | None = None,
    encoder: SiglipVisionEncoder.Config | None = None,
    image_token_id: int | None = None,
    tokens_per_image: int | None = None,
) -> Gemma3MultimodalModel.Config:
    """The text flavor plus the tower of config.json. The keyword overrides are for
    tests."""
    parallelism = parallelism or ParallelismConfig()
    if parallelism.tensor_parallel_degree > 1:
        raise ValueError("Gemma 3 multimodal does not support TP")
    text = text_config or build_model_config(
        flavor,
        parallelism=parallelism,
        seq_len=seq_len,
        attn_backend="sdpa",
        hf_assets_path=hf_assets_path,
    )
    if encoder is None:
        hf = load_hf_config(flavor, hf_assets_path)
        vision = hf["vision_config"]
        encoder = SiglipVisionEncoder.Config(
            dim=vision["hidden_size"],
            hidden_dim=vision["intermediate_size"],
            n_layers=vision["num_hidden_layers"],
            n_heads=vision["num_attention_heads"],
            patch_size=vision["patch_size"],
            image_size=vision["image_size"],
            norm_eps=vision.get("layer_norm_eps", 1e-6),
        )
        image_token_id = hf["image_token_index"]
        tokens_per_image = hf["mm_tokens_per_image"]
    for layer in text.layers:
        inner = layer.attention.inner_attention
        layer.attention.inner_attention = Gemma4MultimodalSDPAInnerAttention.Config(
            # pyrefly: ignore [missing-attribute]
            sliding_window_size=inner.sliding_window_size,
            sharding_config=inner.sharding_config,
            bidirectional_blocks=True,
        )
    fields = {f: getattr(text, f) for f in text.__dataclass_fields__ if f != "_owner"}
    return Gemma3MultimodalModel.Config(
        **fields,
        vision_encoder=encoder,
        # pyrefly: ignore [bad-argument-type]
        image_token_id=image_token_id,
        # pyrefly: ignore [bad-argument-type]
        tokens_per_image=tokens_per_image,
    )
