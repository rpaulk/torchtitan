# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""What Marin needs beyond the existing decoders.

Marin 8B is the Llama 3 decoder (``LlamaForCausalLM``). Marin 32B is the Qwen3
decoder (``Qwen3ForCausalLM``: QK-Norm, head_dim 128) with Llama 3 RoPE
frequency scaling, which ``CosSinRoPE`` does not build.
"""

from dataclasses import dataclass

import torch

from torchtitan.models.common.rope import CosSinRoPE


class MarinRoPE(CosSinRoPE):
    """``CosSinRoPE`` with any ``RoPE.Config.scaling`` of the frequencies."""

    @dataclass(kw_only=True, slots=True)
    class Config(CosSinRoPE.Config):
        pass

    def _precompute_cache(self) -> torch.Tensor:
        cfg = self.config
        inv_freq_F = cfg.inv_freq()
        positions_P = torch.arange(
            cfg.max_context_length, dtype=inv_freq_F.dtype, device=inv_freq_F.device
        )
        angles_PF = torch.outer(positions_P, inv_freq_F).float()
        angles_PD = torch.cat([angles_PF, angles_PF], dim=-1)
        return torch.cat([angles_PD.cos(), angles_PD.sin()], dim=-1)
