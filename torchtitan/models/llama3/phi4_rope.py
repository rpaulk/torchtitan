# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Partial LongRoPE, as HF ``phi3`` computes it for Phi-4-mini.

Only the first ``dim`` features of a head are rotated; the rest pass through.
The rotated features are also multiplied by ``attention_scale``, on q and on k.
Sequences up to ``original_seq_len`` use the ``short_factor`` frequencies and
longer ones the ``long_factor`` frequencies, chosen by the largest position in
the batch. Rotated pairs are adjacent (``ComplexRoPE``'s layout): the state
dict adapter permutes the first ``dim`` q/k rows of every head to match.
"""

# Shape suffixes: P = cached positions, F = rotary frequency pairs, T = tokens.

import math
from dataclasses import dataclass

import spmd_types as spmd
import torch

from torchtitan.models.common.rope import ComplexRoPE, maybe_check_max_pos

__all__ = ["LongRoPE"]


class LongRoPE(ComplexRoPE):
    @dataclass(kw_only=True, slots=True)
    class Config(ComplexRoPE.Config):
        """``dim`` is the rotated width, not the head width."""

        short_factor: tuple[float, ...]
        long_factor: tuple[float, ...]
        original_seq_len: int
        attention_scale: float = 1.0

        def __post_init__(self) -> None:
            for name in ("short_factor", "long_factor"):
                if len(getattr(self, name)) != self.dim // 2:
                    raise ValueError(f"{name} needs {self.dim // 2} entries")
            if self.scaling is not None:
                raise ValueError("LongRoPE does not take another frequency scaling.")

        @property
        def uses_long_factor(self) -> bool:
            return self.max_context_length > self.original_seq_len

    def _precompute_cache(self) -> torch.Tensor:
        """Complex cache ``(P, F)`` of magnitude ``attention_scale``, or
        ``(P, 2, F)`` (short, long) if the context can pass ``original_seq_len``.
        """
        cfg = self.config
        assert isinstance(cfg, LongRoPE.Config)
        exponent_F = torch.arange(0, cfg.dim, 2, dtype=torch.float32) / cfg.dim
        factors = [cfg.short_factor]
        if cfg.uses_long_factor:
            factors.append(cfg.long_factor)
        inv_freq_XF = torch.stack(
            [
                1.0 / (torch.tensor(f, dtype=torch.float32) * cfg.theta**exponent_F)
                for f in factors
            ]
        )
        positions_P = torch.arange(cfg.max_context_length, device=inv_freq_XF.device)
        angles_PXF = (positions_P[:, None, None] * inv_freq_XF).float()
        cache = torch.polar(
            torch.full_like(angles_PXF, cfg.attention_scale), angles_PXF
        )
        return cache if cfg.uses_long_factor else cache[:, 0]

    def _reshape_cache(
        self,
        query: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cfg = self.config
        assert isinstance(cfg, LongRoPE.Config)
        if positions is not None:
            maybe_check_max_pos(positions, max_valid_pos=self.cache.shape[0] - 1)
        cache = self.cache
        if torch.compiler.is_compiling():
            cache = torch.view_as_real(cache).flatten(-2)
        return _select(cache, query.shape[0], positions, cfg.original_seq_len)

    @staticmethod
    def apply_rotary_emb(
        query: torch.Tensor,
        key: torch.Tensor | None,
        rope_cache: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inverse:
            raise NotImplementedError("LongRoPE does not support inverse rotation.")
        # A complex cache has one entry per pair; its real view (compile) one per feature.
        width = rope_cache.shape[-1] * (2 if rope_cache.is_complex() else 1)

        def rotate(x: torch.Tensor) -> torch.Tensor:
            out = ComplexRoPE.apply_rotary_emb(x[..., :width], None, rope_cache)
            assert isinstance(out, torch.Tensor)  # no key, so one tensor
            return torch.cat((out, x[..., width:]), dim=-1)

        if key is None:
            return rotate(query)
        return rotate(query), rotate(key)


@spmd.local_map(
    out_types=(
        {"dp": spmd.V, "cp": spmd.V, "tp": spmd.R},
        spmd.PartitionSpec(("dp", "cp"), None, None),
    )
)
def _select(
    cache: torch.Tensor,
    num_tokens: int,
    positions: torch.Tensor | None,
    original_seq_len: int,
) -> torch.Tensor:
    """Rows of ``cache`` for ``positions``, from its short or long half; ``(T, 1, width)``.

    Without a second half the cache is ``(P, width)``.
    """
    rows = cache[:num_tokens] if positions is None else cache[positions]
    # Under compile the complex cache arrives as floats, so both layouts keep the
    # short/long axis just before the width.
    if cache.dim() == 3:
        if positions is None:
            is_long = torch.tensor(num_tokens > original_seq_len, device=cache.device)
        else:
            is_long = positions.max() >= original_seq_len
        rows = torch.where(is_long, rows[:, 1], rows[:, 0])
    return rows.view(num_tokens, 1, cache.shape[-1])


def attention_scale(
    factor: float, original_seq_len: int, attention_factor: float | None = None
) -> float:
    """HF's LongRoPE cos/sin multiplier."""
    if attention_factor is not None:
        return attention_factor
    if factor <= 1.0:
        return 1.0
    return math.sqrt(1 + math.log(factor) / math.log(original_seq_len))
