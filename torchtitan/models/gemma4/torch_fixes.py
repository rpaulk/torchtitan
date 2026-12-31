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

import logging

logger = logging.getLogger(__name__)


def _scalar_is_written(write) -> bool:
    """Whether ``write`` stores a 0-dim tensor's one element."""
    buffer = bytearray(b"\x00" * 4)
    write(memoryview(buffer), b"\x01\x02\x03\x04", 4, [], [], [])
    return bytes(buffer) == b"\x01\x02\x03\x04"


def fix_scalar_consolidation() -> bool:
    """Make torch's safetensors consolidation write 0-dim tensors.

    Returns:
        True if this call installed the fix; False if torch already handles
        scalars or has no such function.
    """
    try:
        from torch.distributed.checkpoint import _consolidate_hf_safetensors as mod
    except ImportError:
        return False
    write = getattr(mod, "_write_sub_tensor_to_file_optimized", None)
    if write is None or _scalar_is_written(write):
        return False

    def write_with_scalars(
        full_tensor_mv, sub_tensor_bytes, element_size, tensor_shape, *args
    ):
        # A scalar has no dimensions but holds one element.
        if not tensor_shape:
            full_tensor_mv[:element_size] = sub_tensor_bytes
            return
        write(full_tensor_mv, sub_tensor_bytes, element_size, tensor_shape, *args)

    mod._write_sub_tensor_to_file_optimized = write_with_scalars
    logger.info("Patched torch's HF safetensors consolidation to keep 0-dim tensors")
    return True


fix_scalar_consolidation()
