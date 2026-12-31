# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The windowed ViT of EXAONE 4.5 and HyperCLOVA X Think 32B.

Both follow HF's Qwen2.5-VL vision tower: most blocks attend within windows of
merge units, a few attend over the whole frame, with 2D RoPE, RMSNorm and a
gated SiLU MLP. EXAONE 4.5 also uses grouped-query attention; HyperCLOVA X adds
a linear projector after the patch merger.

Shapes: T packed patches, D vision dim.
"""

from dataclasses import dataclass, field

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat
from transformers.vision_utils import (
    get_vision_position_ids,
    get_vision_window_index,
)

from torchtitan.distributed.spmd_types import disable_dense_sp
from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module, ModuleDict
from torchtitan.models.common.flops import active_parameter_flops_per_token
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.vision_encoder import (
    create_block_diagonal_varlen_metadata,
    get_packed_vision_grids,
    VisionAttention,
)
from torchtitan.models.qwen3_5.vision_encoder import PatchMerger


class WindowedVisionBlock(Module):
    """Pre-norm attention and gated SiLU MLP."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        norm1: RMSNorm.Config
        norm2: RMSNorm.Config
        attn: VisionAttention.Config
        gate_proj: Linear.Config
        up_proj: Linear.Config
        down_proj: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.norm1 = config.norm1.build()
        self.norm2 = config.norm2.build()
        self.attn = config.attn.build()
        self.gate_proj = config.gate_proj.build()
        self.up_proj = config.up_proj.build()
        self.down_proj = config.down_proj.build()

    @disable_dense_sp()
    def forward(self, x: torch.Tensor, *, positions, attention_mask) -> torch.Tensor:
        attn_out = self.attn(
            self.norm1(x), positions=positions, attention_mask=attention_mask
        )
        remat.recompute_needs_tensor(attn_out)
        x = x + attn_out
        remat.recompute_needs_tensor(x)
        h = self.norm2(x)
        remat.recompute_needs_tensor(h)
        gate = self.gate_proj(h)
        up = self.up_proj(h)
        remat.recompute_needs_tensor(gate, up)
        return x + self.down_proj(F.silu(gate) * up)


class WindowedVisionEncoder(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_layers: int
        fullatt_block_indexes: tuple[int, ...]
        window_size: int
        patch_size: int = 14
        temporal_patch_size: int = 2
        in_channels: int = 3
        spatial_merge_size: int = 2
        patch_embed_proj: Linear.Config
        block: WindowedVisionBlock.Config
        merger: PatchMerger.Config
        projector: Linear.Config | None = None

        def build_flops_estimator(
            self, encoder: "WindowedVisionEncoder"
        ) -> FlopsEstimator:
            patch_flops = sum(
                active_parameter_flops_per_token(m)
                for m in (encoder.patch_embed, encoder.layers, encoder.merger.norm)
            )
            token_flops = sum(
                active_parameter_flops_per_token(m)
                for m in (
                    encoder.merger.linear_fc1,
                    encoder.merger.linear_fc2,
                    encoder.projector,
                )
                if m is not None
            )
            pair_flops = self.block.attn.flops_per_query_key_pair()
            window = (self.window_size // self.patch_size) ** 2

            def estimate(input_dict) -> int:
                total = 0
                for t, h, w in get_packed_vision_grids(input_dict):
                    patches = t * h * w
                    full = len(self.fullatt_block_indexes)
                    total += patches * patch_flops
                    total += patches // self.spatial_merge_size**2 * token_flops
                    total += pair_flops * (
                        full * t * (h * w) ** 2
                        + (self.num_layers - full) * patches * min(window, h * w)
                    )
                return total

            return estimate

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.spatial_merge_unit = config.spatial_merge_size**2
        # HF applies a Conv3d whose kernel and stride are one patch; patches
        # arrive flattened, so this is the same product as a Linear.
        self.patch_embed = config.patch_embed_proj.build()
        self.layers = ModuleDict(
            {str(i): config.block.build() for i in range(config.num_layers)}
        )
        self.merger = config.merger.build()
        self.projector = (
            None if config.projector is None else config.projector.build()
        )

    @disable_dense_sp()
    def forward(
        self, pixel_values: torch.Tensor, *, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Packed patches ``(T, patch_dim)`` to merged features, as HF orders them."""
        grids = grid_thw.tolist()
        num_patches = pixel_values.shape[0]
        if num_patches != sum(t * h * w for t, h, w in grids):
            raise ValueError("pixel_values does not match grid_thw.")
        device = pixel_values.device
        unit = self.spatial_merge_unit

        host_grids = torch.tensor(grids)
        positions = get_vision_position_ids(host_grids, self.spatial_merge_size)
        window_index, cu_window = get_vision_window_index(
            host_grids,
            spatial_merge_size=self.spatial_merge_size,
            window_size=self.config.window_size,
            patch_size=self.config.patch_size,
        )
        window_index = window_index.to(device)

        def to_window_order(x: torch.Tensor) -> torch.Tensor:
            # Merge units move as a whole.
            return x.reshape(num_patches // unit, unit, -1)[window_index].reshape(
                num_patches, -1
            )

        x = to_window_order(self.patch_embed(pixel_values))
        positions = to_window_order(positions.to(device))
        frame_lengths = [h * w for t, h, w in grids for _ in range(t)]
        window_lengths = cu_window.diff().tolist()
        with spmd.no_typecheck():
            full_mask, window_mask = (
                create_block_diagonal_varlen_metadata(
                    torch.tensor(lengths, device=device),
                    max_segment_length=max(lengths),
                )
                for lengths in (frame_lengths, window_lengths)
            )
        for i, layer in enumerate(self.layers.values()):
            x = layer(
                x,
                positions=positions,
                attention_mask=full_mask
                if i in self.config.fullatt_block_indexes
                else window_mask,
            )
        x = self.merger(x)[torch.argsort(window_index)]
        return x if self.projector is None else self.projector(x)
