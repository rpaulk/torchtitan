# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Clips from videos decoded offline (``scripts/vjepa/decode_videos.py``).

``data_dir`` holds one ``<name>.npy`` per video: ``uint8 [frames, H, W, 3]``,
already at the training frame rate. A batch is a function of
``(seed, dp_rank, step)``, so resume only needs the step.

The crop, flip and normalization follow ``app/vjepa/transforms.py`` (MIT).
"""

import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from torchtitan.components.data.loader import BaseDataLoader
from torchtitan.components.data.types import TrainingMicrobatch
from torchtitan.components.tokenizer import BaseTokenizer

from .masks import MaskConfig, reference_masks, sample_masks

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


class NullTokenizer(BaseTokenizer):
    """The trainer always builds a tokenizer; video training has no text."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseTokenizer.Config):
        pass

    def __init__(self, config: Config, **kwargs: Any) -> None:
        super().__init__()

    def encode(self, *args, **kwargs) -> list[int]:
        raise NotImplementedError("V-JEPA has no text inputs.")

    def decode(self, *args, **kwargs) -> str:
        raise NotImplementedError("V-JEPA has no text inputs.")

    def get_vocab_size(self) -> int:
        return 0


@dataclass(kw_only=True, slots=True)
class VJepaMicrobatch(TrainingMicrobatch):
    input: torch.Tensor
    """Normalized clips ``[B, C, T, H, W]``."""
    masks_enc: list[torch.Tensor]
    masks_pred: list[torch.Tensor]
    labels: torch.Tensor
    """Unused: the targets come from the teacher."""
    loss_token_counts: torch.Tensor
    """Number of clips."""
    routing_token_counts: torch.Tensor

    def as_input_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"input": self.input, "labels": self.labels}
        for i, (enc, pred) in enumerate(zip(self.masks_enc, self.masks_pred)):
            out[f"masks_enc_{i}"] = enc
            out[f"masks_pred_{i}"] = pred
        return out


def crop_params(
    rng: np.random.Generator,
    height: int,
    width: int,
    scale: tuple[float, float],
    ratio: tuple[float, float],
) -> tuple[int, int, int, int]:
    """``_get_param_spatial_crop`` of the reference: ``(top, left, h, w)``."""
    for _ in range(10):
        area = rng.uniform(*scale) * height * width
        aspect = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
        w = int(round(math.sqrt(area * aspect)))
        h = int(round(math.sqrt(area / aspect)))
        if 0 < w <= width and 0 < h <= height:
            top = int(rng.integers(0, height - h + 1))
            left = int(rng.integers(0, width - w + 1))
            return top, left, h, w
    # Central crop fallback.
    in_ratio = width / height
    w, h = width, height
    if in_ratio < min(ratio):
        h = int(round(w / min(ratio)))
    elif in_ratio > max(ratio):
        w = int(round(h * max(ratio)))
    return (height - h) // 2, (width - w) // 2, h, w


def transform_clip(
    frames: np.ndarray,
    rng: np.random.Generator,
    *,
    size: int,
    scale: tuple[float, float],
    ratio: tuple[float, float],
    flip: bool,
) -> torch.Tensor:
    """``uint8 [T, H, W, 3]`` to a normalized ``float32 [3, T, size, size]``."""
    top, left, h, w = crop_params(rng, frames.shape[1], frames.shape[2], scale, ratio)
    crop = np.array(frames[:, top : top + h, left : left + w])
    clip = torch.from_numpy(crop).permute(3, 0, 1, 2).float()
    clip = F.interpolate(clip, size=(size, size), mode="bilinear", align_corners=False)
    if flip and rng.uniform() < 0.5:
        clip = clip.flip(-1)
    mean = torch.tensor(_MEAN).view(3, 1, 1, 1) * 255.0
    std = torch.tensor(_STD).view(3, 1, 1, 1) * 255.0
    return clip.sub_(mean).div_(std)


class VJepaDataLoader(BaseDataLoader):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        data_dir: str
        num_frames: int = 16
        crop_size: int = 256
        patch_size: int = 16
        tubelet_size: int = 2
        random_resize_scale: tuple[float, float] = (0.3, 1.0)
        random_resize_aspect_ratio: tuple[float, float] = (0.75, 1.35)
        horizontal_flip: bool = True
        masks: list[MaskConfig] = field(default_factory=reference_masks)
        seed: int = 239
        fixed_batch: bool = False
        """Repeat step 0's batch, for overfitting checks."""
        num_workers: int = 8
        num_prefetch: int = 2

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        max_context_length: int,
        num_tokens_per_microbatch: int,
        **kwargs: Any,
    ) -> None:
        self.config = config
        self.max_num_documents = None
        self._rank = dp_rank
        self._rank_id = f"dp_rank_{dp_rank}"
        self._grid = (
            config.num_frames // config.tubelet_size,
            config.crop_size // config.patch_size,
            config.crop_size // config.patch_size,
        )
        if max_context_length != math.prod(self._grid):
            raise ValueError(
                f"The data config gives {math.prod(self._grid)} patches per clip but "
                f"the model expects {max_context_length}."
            )
        if num_tokens_per_microbatch % max_context_length:
            raise ValueError(
                "training.num_tokens_per_microbatch_per_dp_rank must be a multiple "
                f"of the {max_context_length} patches of a clip."
            )
        self.batch_size = num_tokens_per_microbatch // max_context_length
        paths = sorted(Path(config.data_dir).glob("*.npy"))
        videos = [np.load(p, mmap_mode="r") for p in paths]
        self._videos = [v for v in videos if len(v) >= config.num_frames]
        if not self._videos:
            raise ValueError(
                f"No video of {config.num_frames}+ frames in {config.data_dir}"
            )
        starts = np.array([len(v) - config.num_frames + 1 for v in self._videos])
        self._weights = starts / starts.sum()
        self._step = 0
        self._pool = ThreadPoolExecutor(max_workers=max(1, config.num_workers))

    def _clip(self, step: int, index: int) -> torch.Tensor:
        cfg = self.config
        rng = np.random.default_rng([cfg.seed, self._rank, step, index])
        video = self._videos[int(rng.choice(len(self._videos), p=self._weights))]
        start = int(rng.integers(0, len(video) - cfg.num_frames + 1))
        return transform_clip(
            video[start : start + cfg.num_frames],
            rng,
            size=cfg.crop_size,
            scale=cfg.random_resize_scale,
            ratio=cfg.random_resize_aspect_ratio,
            flip=cfg.horizontal_flip,
        )

    def batch(self, step: int) -> VJepaMicrobatch:
        """The microbatch of this rank at ``step`` (0-based)."""
        cfg = self.config
        data_step = 0 if cfg.fixed_batch else step
        clips = torch.stack(
            list(
                self._pool.map(
                    lambda i: self._clip(data_step, i), range(self.batch_size)
                )
            )
        )
        mask_rng = torch.Generator().manual_seed(
            int(
                np.random.SeedSequence(
                    [cfg.seed, self._rank, data_step]
                ).generate_state(1, np.uint64)[0]
                >> 1
            )
        )
        duration, height, width = self._grid
        masks = [
            sample_masks(
                mask,
                batch_size=self.batch_size,
                duration=duration,
                height=height,
                width=width,
                iteration=data_step,
                generator=mask_rng,
            )
            for mask in cfg.masks
        ]
        return VJepaMicrobatch(
            input=clips,
            masks_enc=[enc for enc, _ in masks],
            masks_pred=[pred for _, pred in masks],
            labels=torch.zeros(self.batch_size, dtype=torch.long),
            loss_token_counts=torch.tensor(self.batch_size, dtype=torch.int64),
            routing_token_counts=torch.zeros(0, dtype=torch.int64),
        )

    def __iter__(self):
        # A separate single thread: batch() itself fans out over self._pool.
        with ThreadPoolExecutor(max_workers=1) as prefetcher:
            queued = deque()
            next_step = self._step
            while True:
                while len(queued) <= self.config.num_prefetch:
                    queued.append(prefetcher.submit(self.batch, next_step))
                    next_step += 1
                microbatch = queued.popleft().result()
                self._step += 1
                yield microbatch

    def state_dict(self) -> dict[str, Any]:
        return {self._rank_id: {"step": self._step}}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self._rank_id not in state_dict:
            raise ValueError(
                f"No data loader state for {self._rank_id}: resume with the same "
                "data-parallel degree."
            )
        self._step = state_dict[self._rank_id]["step"]

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
