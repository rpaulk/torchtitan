# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The 0-dim safetensors fix reaches every writer binding, whatever was imported first."""

import subprocess
import sys

import pytest

_CHECK = """
import importlib
importlib.import_module({first!r})
import torchtitan.models.gemma4
from torchtitan.models.gemma4.torch_fixes import _scalar_is_written, _WRITER, _WRITER_MODULES
for name in _WRITER_MODULES:
    try:
        mod = importlib.import_module(name)
    except ImportError:
        continue
    assert _scalar_is_written(getattr(mod, _WRITER)), name
"""


@pytest.mark.parametrize(
    "first",
    [
        "torch.distributed.checkpoint._consolidate_hf_safetensors",
        "torchtitan.components.checkpointer.dcp",
        "torchtitan.components.checkpointer.torch_checkpointing",
    ],
)
def test_every_binding_writes_scalars(first):
    # A fresh process: the import order is what is under test.
    subprocess.run([sys.executable, "-c", _CHECK.format(first=first)], check=True)
