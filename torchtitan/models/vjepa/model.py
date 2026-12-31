# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""V-JEPA 2 context encoder, predictor and EMA teacher.

Follows facebookresearch/vjepa2 (``src/models``, MIT) as trained by
``app/vjepa/train.py``. Unlike the Hugging Face forward, which encodes all
patches and masks the output, the context encoder here sees only the visible
patches.

Shape suffixes are not used; ``B`` batch, ``N`` all patches, ``K`` kept patches.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple, Self

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.config import PrecisionConfig, TORCH_DTYPE_MAP
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.spmd_types import annotate_replicated_parameters
from torchtitan.distributed.utils import get_local_tensor
from torchtitan.models.base.model import BaseModel
from torchtitan.models.base.module import Module

_INIT_STD = 0.02


class Linear(nn.Linear, Module):
    """Linear with the reference init. ``init_scale`` is its per-depth rescale."""

    init_scale: float = 1.0

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.weight, std=_INIT_STD)
        with torch.no_grad():
            self.weight.div_(self.init_scale)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class LayerNorm(nn.LayerNorm, Module):
    pass


class Conv3d(nn.Conv3d, Module):
    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.weight, std=_INIT_STD)
        # pyrefly: ignore [bad-argument-type]
        nn.init.zeros_(self.bias)


def gather_patches(x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Select patches ``ids[B, K]`` from ``x[B, N, D]``."""
    return torch.gather(x, 1, ids.unsqueeze(-1).expand(-1, -1, x.size(-1)))


def _rotate(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Rotary embedding of one axis, ``x[B, heads, N, D]``, ``pos`` broadcasting to ``[B, 1, N]``.

    The frequencies are tiled (``repeat``) rather than interleaved while pairs
    are adjacent. The reference calls this a bug but keeps it, because the
    released weights were trained with it.

    The ops matter for precision and are the reference's: under CUDA autocast
    ``**`` promotes ``omega`` to float32 and ``einsum`` brings the angles back
    to the compute dtype. A plain multiply would leave them in float32.
    """
    dim = x.size(-1)
    omega = torch.arange(dim // 2, dtype=x.dtype, device=x.device)
    omega /= dim / 2.0
    omega = 1.0 / 10000**omega
    freq = torch.einsum("..., f -> ... f", pos, omega)
    sin = freq.sin().repeat(1, 1, 1, 2)
    cos = freq.cos().repeat(1, 1, 1, 2)
    y1, y2 = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
    rotated = torch.stack((-y2, y1), dim=-1).flatten(-2)
    return x * cos + rotated * sin


class Attention(Module):
    """Bidirectional 3D-RoPE self-attention, run with SDPA (no mask, no causality)."""

    def __init__(self, dim: int, num_heads: int, grid_size: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.grid_size = grid_size
        self.axis_dim = 2 * ((self.head_dim // 3) // 2)
        self.qkv = Linear(dim, 3 * dim, bias=True)
        self.proj = Linear(dim, dim, bias=True)

    def _rope(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        per_frame = self.grid_size * self.grid_size
        frame = ids // per_frame
        in_frame = ids - per_frame * frame
        height = in_frame // self.grid_size
        width = in_frame - self.grid_size * height
        d = self.axis_dim
        parts = [
            _rotate(x[..., i * d : (i + 1) * d], pos.unsqueeze(1))
            for i, pos in enumerate((frame, height, width))
        ]
        parts.append(x[..., 3 * d :])
        return torch.cat(parts, dim=-1)

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        qkv = self.qkv(x).unflatten(-1, (3, self.num_heads, -1))
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self._rope(q, ids), self._rope(k, ids)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(batch, length, dim))


class MLP(Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = Linear(dim, hidden_dim, bias=True)
        self.fc2 = Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        grid_size: int,
        eps: float,
        layer_id: int,
    ) -> None:
        super().__init__()
        self.attention_norm = LayerNorm(dim, eps=eps)
        self.attention = Attention(dim, num_heads, grid_size)
        self.ffn_norm = LayerNorm(dim, eps=eps)
        self.mlp = MLP(dim, int(dim * mlp_ratio))
        self.attention.proj.init_scale = math.sqrt(2.0 * (layer_id + 1))
        self.mlp.fc2.init_scale = math.sqrt(2.0 * (layer_id + 1))

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), ids)
        return x + self.mlp(self.ffn_norm(x))


class Encoder(Module):
    """ViT over tubelets. ``ids`` removes the other patches before the first block."""

    def __init__(self, config: "VJepa2Model.Config") -> None:
        super().__init__()
        tubelet = (config.tubelet_size, config.patch_size, config.patch_size)
        self.patch_embed = Conv3d(
            config.in_chans, config.embed_dim, kernel_size=tubelet, stride=tubelet
        )
        self.layers = nn.ModuleList(
            Block(
                config.embed_dim,
                config.num_heads,
                config.mlp_ratio,
                config.grid_size,
                config.layer_norm_eps,
                i,
            )
            for i in range(config.depth)
        )
        self.norm = LayerNorm(config.embed_dim, eps=config.layer_norm_eps)

    def forward(
        self, clips: torch.Tensor, ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``clips[B, C, T, H, W]``; returns ``[B, K, D]`` (``K = N`` without ``ids``)."""
        x = self.patch_embed(clips).flatten(2).transpose(1, 2)
        if ids is None:
            ids = torch.arange(x.size(1), device=x.device).expand(x.size(0), -1)
        else:
            x = gather_patches(x, ids)
        for block in self.layers:
            x = block(x, ids)
        return self.norm(x)


class Predictor(Module):
    """Predicts teacher features at target positions from the context features."""

    def __init__(self, config: "VJepa2Model.Config") -> None:
        super().__init__()
        dim = config.pred_embed_dim
        self.embed = Linear(config.embed_dim, dim, bias=True)
        self.mask_tokens = nn.Parameter(torch.empty(config.num_mask_tokens, 1, 1, dim))
        self.layers = nn.ModuleList(
            Block(
                dim,
                config.pred_num_heads,
                config.mlp_ratio,
                config.grid_size,
                config.layer_norm_eps,
                i,
            )
            for i in range(config.pred_depth)
        )
        self.norm = LayerNorm(dim, eps=config.layer_norm_eps)
        self.proj = Linear(dim, config.embed_dim, bias=True)

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.mask_tokens)

    def forward(
        self,
        context: torch.Tensor,
        context_ids: torch.Tensor,
        target_ids: torch.Tensor,
        mask_index: int = 0,
    ) -> torch.Tensor:
        """Returns ``[B, K_target, D_encoder]``.

        ``mask_index`` is the clip-length group. The reference training loop
        passes 0 for a single ``dataset_fpcs`` value, whatever the mask config.
        """
        x = self.embed(context)
        batch, num_context, dim = x.shape
        token = self.mask_tokens[mask_index % self.mask_tokens.size(0)]
        x = torch.cat([x, token.expand(batch, target_ids.size(1), dim)], dim=1)
        ids = torch.cat([context_ids, target_ids], dim=1)
        # Run in patch order, then restore context-then-target order.
        order = torch.argsort(ids, dim=1)
        ids = torch.gather(ids, 1, order)
        x = gather_patches(x, order)
        for block in self.layers:
            x = block(x, ids)
        x = self.norm(x)
        x = gather_patches(x, torch.argsort(order, dim=1))
        return self.proj(x[:, num_context:])


class VJepa2Output(NamedTuple):
    preds: list[torch.Tensor]
    """Predictor outputs ``[B, K_target, D]``, one per mask."""
    targets: list[torch.Tensor]
    """Layer-normed teacher outputs at the same positions, no gradient."""
    context: list[torch.Tensor]
    """Context encoder outputs, detached, for collapse monitoring."""


class VJepa2Model(BaseModel):
    """Context encoder, predictor and frozen EMA teacher (``target_encoder``).

    The teacher is a submodule so FSDP shards it and checkpoints hold it. It
    changes only through :meth:`update_teacher`.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        img_size: int = 256
        patch_size: int = 16
        tubelet_size: int = 2
        num_frames: int = 16
        in_chans: int = 3
        embed_dim: int = 1024
        depth: int = 24
        num_heads: int = 16
        mlp_ratio: float = 4.0
        pred_embed_dim: int = 384
        pred_depth: int = 12
        pred_num_heads: int = 12
        num_mask_tokens: int = 10
        layer_norm_eps: float = 1e-6
        compute_dtype: Literal["bfloat16", "float32"] = "bfloat16"
        """``torch.autocast`` dtype of the forward pass. Parameters, gradients and
        optimizer state stay float32, as in the reference's mixed precision."""
        max_context_length: int = field(init=False, default=0)
        """Patches per clip, derived from the sizes above."""

        def __post_init__(self) -> None:
            if self.compute_dtype not in ("bfloat16", "float32"):
                raise ValueError(f"Unsupported compute_dtype {self.compute_dtype!r}")
            if self.img_size % self.patch_size or self.num_frames % self.tubelet_size:
                raise ValueError("Clips must divide evenly into tubelets.")
            self.max_context_length = (
                self.num_frames // self.tubelet_size * self.grid_size**2
            )

        @property
        def grid_size(self) -> int:
            return self.img_size // self.patch_size

        def get_parameter_counts(self, model: nn.Module) -> tuple[int, int]:
            total = sum(p.numel() for p in model.parameters())
            return total, total

        # pyrefly: ignore [bad-override]
        def build_flops_estimator(self, model: nn.Module, *, seq_len: int):
            """Approximate: linear layers only, teacher forward, student forward and backward."""

            def count(module: nn.Module) -> int:
                return sum(p.numel() for p in module.parameters())

            # pyrefly: ignore [bad-argument-type]
            encoder, predictor = count(model.encoder), count(model.predictor)

            def estimate(input_dict: dict[str, Any]) -> int:
                batch = input_dict["input"].shape[0]
                flops = 2 * encoder * seq_len
                for i in range(sum(k.startswith("masks_enc_") for k in input_dict)):
                    context = input_dict[f"masks_enc_{i}"].shape[1]
                    target = input_dict[f"masks_pred_{i}"].shape[1]
                    flops += 6 * (encoder * context + predictor * (context + target))
                return batch * flops

            return estimate

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        self.predictor = Predictor(config)
        self.target_encoder = Encoder(config)
        self.target_encoder.requires_grad_(False)

    def init_states(self, *, buffer_device: torch.device | None = None) -> None:
        super().init_states(buffer_device=buffer_device)
        # The teacher starts as a copy of the context encoder.
        with torch.no_grad():
            for target, source in zip(
                self.target_encoder.parameters(),
                self.encoder.parameters(),
                strict=True,
            ):
                target.copy_(source)

    def forward(
        self,
        clips: torch.Tensor,
        masks_enc: list[torch.Tensor],
        masks_pred: list[torch.Tensor],
    ) -> VJepa2Output:
        """``clips[B, C, T, H, W]`` and, per mask, patch indices ``[B, K]``."""
        dim = self.config.embed_dim
        with torch.autocast(
            clips.device.type,
            dtype=torch.bfloat16,
            enabled=self.config.compute_dtype == "bfloat16",
        ):
            with torch.no_grad():
                full = F.layer_norm(self.target_encoder(clips), (dim,))
            preds, context = [], []
            for enc_ids, pred_ids in zip(masks_enc, masks_pred, strict=True):
                z = self.encoder(clips, enc_ids)
                context.append(z.detach())
                preds.append(self.predictor(z, enc_ids, pred_ids))
            targets = [gather_patches(full, ids) for ids in masks_pred]
        return VJepa2Output(preds, targets, context)

    @torch.no_grad()
    def update_teacher(self, momentum: float) -> None:
        """``teacher = momentum * teacher + (1 - momentum) * encoder``."""
        teacher = [get_local_tensor(p) for p in self.target_encoder.parameters()]
        student = [get_local_tensor(p) for p in self.encoder.parameters()]
        torch._foreach_mul_(teacher, momentum)
        torch._foreach_add_(teacher, student, alpha=1 - momentum)

    def preprocess_inputs(
        self,
        input_dict: dict[str, Any],
        *,
        parallelism_context: ParallelismContext,
        parallelism: ParallelismConfig,
        max_num_documents: int | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any], dict[str, Any]]:
        num_masks = sum(k.startswith("masks_enc_") for k in input_dict)
        model_kwargs = {
            "masks_enc": [input_dict[f"masks_enc_{i}"] for i in range(num_masks)],
            "masks_pred": [input_dict[f"masks_pred_{i}"] for i in range(num_masks)],
        }
        # The targets come from the teacher inside forward; labels are unused.
        return input_dict["input"], input_dict["labels"], model_kwargs, {}

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> Self:
        """Activation checkpointing per block, then plain FSDP."""
        local_compile.apply()
        with parallelism_context.activate_spmd():
            if activation_remat is not None:
                for name, blocks in (
                    ("encoder", self.encoder.layers),
                    ("predictor", self.predictor.layers),
                ):
                    for layer_id, block in blocks.named_children():
                        # pyrefly: ignore [not-callable]
                        block.configure_remat_regions([])
                        block.forward = remat.checkpoint(
                            region_name=f"{name}.{layer_id}",
                            preserve_rng_state=False,
                        )(block.forward)
            annotate_replicated_parameters(self, parallelism_context)
            self._apply_fsdp(
                parallelism_context=parallelism_context,
                precision=precision,
                parallelism=parallelism,
            )
        return self

    def _apply_fsdp(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
    ) -> None:
        from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard

        from torchtitan.distributed.fsdp import (
            disable_fsdp_gradient_division,
            enable_fsdp_symm_mem,
            mixed_precision_policy,
            resolve_fsdp_mesh,
        )

        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
        fsdp_config: dict[str, Any] = {
            "mesh": dp_mesh,
            "mp_policy": mixed_precision_policy(
                self,
                param_dtype=TORCH_DTYPE_MAP[precision.param_dtype],
                reduce_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
                # Keep autocast's dtypes across FSDP units. Casting inputs to
                # the float32 param_dtype would turn the bfloat16 residual
                # stream into float32 at every block, unlike the reference.
                cast_forward_inputs=False,
            ),
        }
        if dp_mesh_dims is not None:
            fsdp_config["dp_mesh_dims"] = dp_mesh_dims
        if parallelism.storage_sharding.enable_cpu_offloading:
            fsdp_config["offload_policy"] = CPUOffloadPolicy()

        # The teacher gets its own units: a parameter left in the root unit would
        # stay unsharded when no backward follows its forward.
        for part in (self.encoder, self.predictor, self.target_encoder):
            for block in part.layers:
                fully_shard(block, **fsdp_config)
            fully_shard(part, **fsdp_config)
        fully_shard(self, **fsdp_config)
        enable_fsdp_symm_mem(self, parallelism.storage_sharding.symm_mem_scope)
        disable_fsdp_gradient_division(self)
