# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Decode videos to ``uint8 [frames, H, W, 3]`` ``.npy`` files for the data loader.

Runs outside torchtitan, in an environment with ``av`` and ``numpy``::

    python decode_videos.py out_dir video.mp4 [video.mp4 ...]
"""

import argparse
from pathlib import Path

# pyrefly: ignore [missing-import]
import av
import numpy as np


def decode(path: str, *, fps: float, short_side: int) -> np.ndarray:
    frames = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        next_time, start = 0.0, None
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            start = frame.time if start is None else start
            # The first frame at or after each sampling time.
            if frame.time - start + 1e-6 < next_time:
                continue
            scale = short_side / min(frame.width, frame.height)
            image = frame.to_ndarray(
                format="rgb24",
                width=2 * round(frame.width * scale / 2),
                height=2 * round(frame.height * scale / 2),
                interpolation="BILINEAR",
            )
            frames.append(image)
            next_time += 1.0 / fps
    return np.stack(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("videos", nargs="+")
    # The reference samples at 4 fps.
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--short-side", type=int, default=320)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for video in args.videos:
        frames = decode(video, fps=args.fps, short_side=args.short_side)
        out = args.out_dir / f"{Path(video).stem}.npy"
        np.save(out, frames)
        print(f"{video}: {frames.shape} -> {out} ({out.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
