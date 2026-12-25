# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""What accelerator graph capture needs: model inputs of constant structure and no copy from the
CPU inside the forward. The replay test needs a CUDA build."""

import pytest
import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.accelerator_graph import (
    accelerator_graph_teardown,
    AcceleratorGraphInputSpec,
    accelerator_graphs_supported,
    wrap_fwd_bwd_with_accelerator_graph,
)
from torchtitan.experiments.gemma4 import build_model_config

FLAVORS = ["debugmodel", "debugmodel_moe"]
T = 24


def _model(flavor, attn_backend="sdpa", device="cpu"):
    cfg = build_model_config(
        flavor,
        parallelism=ParallelismConfig(),
        attn_backend=attn_backend,
        seq_len=64,
    )
    torch.manual_seed(0)
    with torch.device(device):
        model = cfg.build()
        model.init_states()
    return model


def _positions(*lengths, device="cpu"):
    return torch.cat([torch.arange(n, device=device) for n in lengths])


def test_packing_keeps_one_input_structure():
    """With a packing pipeline, one- and many-document batches must look alike."""
    model = _model("debugmodel")
    single = model._get_attention_metadata(_positions(T), max_num_documents=4)
    packed = model._get_attention_metadata(_positions(10, T - 10), max_num_documents=4)
    spec = AcceleratorGraphInputSpec(single)
    assert len(spec.flatten(single)) == len(spec.flatten(packed)) == 1
    assert all(isinstance(x, torch.Tensor) for x in spec.flatten(packed))


@pytest.mark.parametrize("max_num_documents", [None, 1])
def test_one_document_without_packing_stays_plain_causal(max_num_documents):
    """No ids, so SDPA gets is_causal=True as in HF."""
    model = _model("debugmodel")
    metadata = model._get_attention_metadata(
        _positions(T), max_num_documents=max_num_documents
    )
    (document,) = metadata.values()
    assert document.document_ids is None


@pytest.mark.parametrize("flavor", FLAVORS)
def test_forward_builds_no_tensor_from_python_data(flavor, monkeypatch):
    """``torch.tensor(..., device=cuda)`` copies from the CPU, which capture rejects."""
    model = _model(flavor)
    positions = _positions(T)
    metadata = model._get_attention_metadata(positions, max_num_documents=4)
    tokens = torch.arange(T)

    def forbidden(*args, **kwargs):
        raise AssertionError("torch.tensor inside the forward")

    monkeypatch.setattr(torch, "tensor", forbidden)
    model(tokens, positions, metadata)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and accelerator_graphs_supported()),
    reason="needs CUDA graph capture",
)
@pytest.mark.parametrize("attn_backend", ["sdpa", "flex"])
@pytest.mark.parametrize("flavor", FLAVORS)
def test_graph_replay_matches_eager(flavor, attn_backend):
    """One captured forward-backward serves one- and many-document batches."""
    # bf16 as in training; torch's fp32 _grouped_mm copies from the CPU.
    model = _model(flavor, attn_backend, device="cuda")
    for param in model.parameters():  # buffers such as the RoPE cache stay fp32
        param.data = param.data.to(torch.bfloat16)

    def forward_backward(tokens, positions, metadata):
        logits = model(tokens, positions, metadata)
        loss = logits.float().square().mean()
        loss.backward()
        return loss.detach()

    g = torch.Generator().manual_seed(1)
    batches = []
    for lengths in [(T,), (10, T - 10), (T,), (7, 9, T - 16), (T,), (5, T - 5)]:
        tokens = torch.randint(0, 2048, (T,), generator=g).cuda()
        positions = _positions(*lengths, device="cuda")
        metadata = model._get_attention_metadata(positions, max_num_documents=4)
        batches.append((tokens, positions, metadata))

    def run(fn):
        results = []
        for batch in batches:
            model.zero_grad(set_to_none=True)
            loss = fn(*batch).clone()
            grads = [p.grad.float().clone() for p in model.parameters()]
            results.append((loss, grads))
        return results

    expected = run(forward_backward)
    model.zero_grad(set_to_none=True)
    graphed = wrap_fwd_bwd_with_accelerator_graph(
        forward_backward, parameters=model.parameters(), num_warmup_iterations=1
    )
    try:
        actual = run(graphed)
    finally:
        accelerator_graph_teardown()
    for (loss, grads), (ref_loss, ref_grads) in zip(actual, expected, strict=True):
        torch.testing.assert_close(loss, ref_loss, rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(grads, ref_grads, rtol=1e-2, atol=1e-3)
