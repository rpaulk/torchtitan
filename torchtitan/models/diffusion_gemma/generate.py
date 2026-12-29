# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Block-diffusion generation: HF DiffusionGemmaGenerationMixin.generate at batch size 1.

Canvas by canvas: the encoder caches the new tokens, then the decoder denoises a random canvas,
accepting at each step the lowest-entropy tokens (entropy-bounded sampling) and re-drawing the rest,
until the prediction is stable and confident. Random draws are made in HF's order.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.distributions import Categorical

from .model import DiffusionGemmaModel, PrefixKV


@dataclass(frozen=True, kw_only=True)
class SamplingConfig:
    """Defaults are the released generation_config.json."""

    max_new_tokens: int = 256
    max_denoising_steps: int = 48
    t_max: float = 0.8
    t_min: float = 0.4
    entropy_bound: float = 0.1
    stability_threshold: int = 1
    confidence_threshold: float = 0.005
    eos_token_id: Sequence[int] = (1, 106, 50)
    pad_token_id: int = 0

    @classmethod
    def from_hf(cls, hf_assets_path: str, **overrides) -> SamplingConfig:
        with open(Path(hf_assets_path) / "generation_config.json") as f:
            hf = json.load(f)
        values = {k: v for k, v in hf.items() if k in cls.__dataclass_fields__}
        values["entropy_bound"] = hf["sampler_config"]["entropy_bound"]
        return cls(**{**values, **overrides})


def accept_tokens(
    current: torch.Tensor,
    denoised: torch.Tensor,
    logits: torch.Tensor,
    entropy_bound: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Take the lowest-entropy tokens while their summed entropy minus the largest one stays
    within the bound. Returns the accepted canvas and its mask."""
    entropy = Categorical(logits=logits).entropy()
    ordered, index = torch.sort(entropy, dim=-1)
    selected = torch.cumsum(ordered, dim=-1) - ordered <= entropy_bound
    mask = torch.zeros_like(selected).scatter(-1, index, selected)
    return torch.where(mask, denoised, current), mask


@torch.no_grad()
def generate(
    model: DiffusionGemmaModel,
    prompt: torch.Tensor,
    config: SamplingConfig = SamplingConfig(),
    *,
    pixel_values: torch.Tensor | None = None,
    image_position_ids: torch.Tensor | None = None,
    canvas_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """``prompt`` ``[T]`` -> ``[T + k * canvas]``; tokens after EOS are padding.

    ``canvas_ids`` is an optional starting canvas for the first block.
    """
    device = prompt.device
    canvas_length = model.canvas_length
    vocab_size = model.global_vocab_size
    tokens = prompt.reshape(-1)
    max_length = tokens.numel() + config.max_new_tokens
    eos = torch.tensor(list(config.eos_token_id), device=device)

    def random_canvas() -> torch.Tensor:
        return torch.randint(0, vocab_size, (1, canvas_length), device=device)[0]

    cache: PrefixKV | None = None
    new_tokens = tokens
    for _ in range(-(-config.max_new_tokens // canvas_length)):
        _, cache = model.encode(
            new_tokens,
            past=cache,
            pixel_values=pixel_values,
            image_position_ids=image_position_ids,
        )
        pixel_values = image_position_ids = None  # cached with the prompt

        # HF draws the canvas even when one is given.
        current = random_canvas()
        if canvas_ids is not None:
            current, canvas_ids = canvas_ids.reshape(-1), None
        argmax = current
        logits = None
        history = torch.full(
            (config.stability_threshold, canvas_length),
            -1,
            dtype=torch.long,
            device=device,
        )
        for step in reversed(range(1, config.max_denoising_steps + 1)):
            raw = model.decode(current, cache, self_conditioning_logits=logits)
            temperature = config.t_min + (config.t_max - config.t_min) * (
                torch.tensor(step, device=device, dtype=torch.int32)
                / config.max_denoising_steps
            )
            processed = raw / temperature
            probs = torch.softmax(processed, dim=-1, dtype=torch.float32)
            denoised = torch.multinomial(probs, num_samples=1)[:, 0]
            argmax = processed.argmax(-1)
            accepted, mask = accept_tokens(
                current, denoised, processed, config.entropy_bound
            )
            current = torch.where(mask, accepted, random_canvas())

            stable = True
            if config.stability_threshold:
                stable = bool((history == argmax).all())
                history = torch.roll(history, shifts=-1, dims=0)
                history[-1] = argmax
            confident = bool(
                Categorical(logits=processed).entropy().mean()
                < config.confidence_threshold
            )
            logits = processed.to(model.tok_embeddings.weight.dtype)
            if stable and confident:
                break

        tokens = torch.cat([tokens, argmax])
        is_eos = torch.isin(argmax, eos)
        if bool(is_eos.any()) or tokens.numel() >= max_length:
            if bool(is_eos.any()):
                first = int(is_eos.int().argmax())
                tokens[tokens.numel() - canvas_length + first + 1 :] = (
                    config.pad_token_id
                )
            break
        new_tokens = argmax
    return tokens


__all__ = ["SamplingConfig", "accept_tokens", "generate"]
