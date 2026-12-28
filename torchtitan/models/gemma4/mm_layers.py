# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Layers shared by the Gemma 4 vision and audio encoders.

Every operation keeps HF's precision: the weights' dtype (bfloat16 as released), with RMSNorm computed
in fp32. Submodule names follow the released checkpoints, so no key renaming is needed.
"""

from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn

from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import Linear

LINEAR_INIT = {"weight": partial(nn.init.trunc_normal_, std=0.02), "bias": nn.init.zeros_}


def linear(in_features: int, out_features: int, *, bias: bool = False) -> Linear:
    return Linear.Config(
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        param_init=LINEAR_INIT,
    ).build()


class LayerNorm(nn.LayerNorm, Module):
    pass


class Conv1d(nn.Conv1d, Module):
    pass


class Conv2d(nn.Conv2d, Module):
    pass


class RMSNorm(Module):
    """HF Gemma4RMSNorm: normalize and scale in fp32, then cast back."""

    def __init__(self, dim: int, eps: float = 1e-6, *, with_scale: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if with_scale else None

    def reset_parameters(self) -> None:
        if self.weight is not None:
            nn.init.ones_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        out = x_f * torch.pow(x_f.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        if self.weight is not None:
            out = out * self.weight.float()
        return out.type_as(x)


class ClippableLinear(Module):
    """Bias-free linear with the checkpoint's activation clipping ranges (E2B/E4B towers)."""

    _BUFFERS = ("input_min", "input_max", "output_min", "output_max")

    def __init__(self, in_features: int, out_features: int, *, clipped: bool):
        super().__init__()
        self.clipped = clipped
        self.linear = linear(in_features, out_features)
        if clipped:
            for name in self._BUFFERS:
                value = float("inf") if name.endswith("max") else float("-inf")
                self.register_buffer(name, torch.tensor(value))

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if self.clipped:
            for name in self._BUFFERS:
                value = float("inf") if name.endswith("max") else float("-inf")
                getattr(self, name).fill_(value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.clipped:
            x = torch.clamp(x, self.input_min, self.input_max)
        x = self.linear(x)
        if self.clipped:
            x = torch.clamp(x, self.output_min, self.output_max)
        return x


class MultimodalProjector(Module):
    """HF Gemma4MultimodalEmbedder: scaleless RMSNorm, then a projection into the text width.

    ``cast_input`` is the gemma4_unified (12B) variant, which first casts to the weight dtype.
    """

    def __init__(self, in_dim: int, out_dim: int, *, cast_input: bool = False):
        super().__init__()
        self.cast_input = cast_input
        self.embedding_projection = linear(in_dim, out_dim)
        self.embedding_pre_projection_norm = RMSNorm(in_dim, with_scale=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cast_input:
            x = x.to(self.embedding_projection.weight.dtype)
        return self.embedding_projection(self.embedding_pre_projection_norm(x))
