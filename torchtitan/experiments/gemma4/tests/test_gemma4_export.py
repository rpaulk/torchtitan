# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF export round trip on the debug models (CPU): HF keys -> native model -> HF keys, bitwise."""

import pytest
import torch

from torchtitan.config.parallelism import ParallelismConfig

from torchtitan.experiments.gemma4 import build_model_config
from torchtitan.experiments.gemma4.state_dict_adapter import Gemma4StateDictAdapter

pytest.importorskip("transformers")
from transformers import Gemma4ForCausalLM  # noqa: E402

from .test_gemma4_hf_parity import _hf_config  # noqa: E402

_PREFIX = "model.language_model."


def _random_like(t: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    return torch.randn(t.shape, generator=g).to(torch.bfloat16)


def _assert_bitwise(a: torch.Tensor, b: torch.Tensor, key: str) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape, key
    a_bytes = a.contiguous().reshape(-1).view(torch.uint8)
    b_bytes = b.contiguous().reshape(-1).view(torch.uint8)
    assert torch.equal(a_bytes, b_bytes), key


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
def test_export_roundtrip_bitwise(flavor):
    g = torch.Generator().manual_seed(0)
    # Key set and shapes come from transformers; values are random, distinct per tensor.
    source = {
        _PREFIX + k[len("model.") :]: _random_like(v, g)
        for k, v in Gemma4ForCausalLM(_hf_config(flavor)).state_dict().items()
        if k.startswith("model.")
    }
    cfg = build_model_config(
        flavor, parallelism=ParallelismConfig(), attn_backend="sdpa", seq_len=64
    )
    adapter = Gemma4StateDictAdapter(cfg, None)
    released = dict(source)
    released["model.vision_tower.dummy.weight"] = torch.zeros(1)
    # Released E2B/E4B checkpoints also store k/v for KV-shared layers, which are unused.
    unused = [
        f"{_PREFIX}layers.{i}.self_attn.{name}.weight"
        for i in adapter.kv_shared
        for name in ("k_proj", "v_proj", "k_norm")
    ]
    assert not set(unused) & set(source)
    released.update({k: torch.zeros(1) for k in unused})

    with torch.device("meta"):
        model = cfg.build()
    model.load_state_dict(adapter.from_hf(released), strict=True, assign=True)
    native = model.state_dict()
    _assert_bitwise(
        native["lm_head.weight"], native["tok_embeddings.weight"], "lm_head tie"
    )

    exported = adapter.to_hf(native)
    assert set(exported) == set(source)
    for k, v in source.items():
        _assert_bitwise(exported[k], v, k)

    back = adapter.from_hf(exported)
    assert set(back) == set(native)
    for k, v in native.items():
        _assert_bitwise(back[k], v, k)
