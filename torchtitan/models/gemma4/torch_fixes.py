# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Workarounds for PyTorch bugs that Gemma 4 hits. Each is applied only when needed.

0-dim tensors in HF safetensors consolidation
    ``_write_sub_tensor_to_file_optimized`` returns early on an empty shape, so a
    consolidated HF export holds zeros for every 0-dim tensor, such as the
    activation clip ranges of Gemma 4's vision/audio encoders. Reported in
    https://github.com/pytorch/pytorch/issues/199895 and fixed in
    https://github.com/pytorch/pytorch/pull/199898, whose change this repeats.

    TODO: delete this file once the fix is in the torch torchtitan requires.
"""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger(__name__)


def _scalar_is_written(write) -> bool:
    """Whether ``write`` stores a 0-dim tensor's one element."""
    buffer = bytearray(b"\x00" * 4)
    write(memoryview(buffer), b"\x01\x02\x03\x04", 4, [], [], [])
    return bytes(buffer) == b"\x01\x02\x03\x04"


# Modules that call the writer: torch's DCP consolidation, and torch_checkpointing,
# which imports it by name and so keeps its own binding.
_WRITER_MODULES = (
    "torch.distributed.checkpoint._consolidate_hf_safetensors",
    "torch_checkpointing.hf.consolidation",
)
_WRITER = "_write_sub_tensor_to_file_optimized"


def _with_scalars(write):
    def write_with_scalars(
        full_tensor_mv, sub_tensor_bytes, element_size, tensor_shape, *args
    ):
        # A scalar has no dimensions but holds one element.
        if not tensor_shape:
            full_tensor_mv[:element_size] = sub_tensor_bytes
            return
        write(full_tensor_mv, sub_tensor_bytes, element_size, tensor_shape, *args)

    return write_with_scalars


def fix_scalar_consolidation() -> list[str]:
    """Make every binding of torch's safetensors writer store 0-dim tensors.

    Returns:
        The modules whose binding this call patched.
    """
    patched = []
    for name in _WRITER_MODULES:
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        write = getattr(mod, _WRITER, None)
        if write is None or _scalar_is_written(write):
            continue
        setattr(mod, _WRITER, _with_scalars(write))
        patched.append(name)
    if patched:
        logger.info(
            f"Patched HF safetensors consolidation to keep 0-dim tensors: {patched}"
        )
    return patched


fix_scalar_consolidation()
