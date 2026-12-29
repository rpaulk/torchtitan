# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""LFM2 MoE under ``model.parallelize`` on one device with SPMD type checking (GPU)."""

import pytest
import spmd_types as spmd
import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.lfm2.flavors import make_model_config

_VOCAB = 512


def _config(attn_backend="flex"):
    return make_model_config(
        attn_backend,
        seq_len=64,
        parallelism=ParallelismConfig(),
        dim=64,
        layer_types=["conv", "full_attention", "conv", "full_attention"],
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=96,
        vocab_size=_VOCAB,
        num_dense_layers=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_hidden_dim=48,
        use_expert_bias=True,
    )


@pytest.fixture(scope="module")
def parallelism_context():
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=1)
    context = ParallelismContext(
        dp_replicate=1,
        dp_shard=1,
        cp=1,
        tp=1,
        pp=1,
        ep=1,
        world_size=1,
        enable_sequence_parallel=False,
    )
    context.build_mesh()
    yield context
    dist.destroy_process_group()


def _full(t):
    return t.full_tensor() if hasattr(t, "full_tensor") else t


def _batch():
    """Two packed documents."""
    tokens = torch.randint(1, _VOCAB, (48,), generator=torch.Generator().manual_seed(1))
    return {
        "input": tokens.cuda(),
        "labels": tokens.roll(-1).cuda(),
        "positions": torch.cat([torch.arange(20), torch.arange(28)]).cuda(),
    }


def _parallelize(config, context, dump_folder, remat=None):
    torch.manual_seed(0)
    with context.activate_spmd():
        with torch.device("meta"):
            model = config.build()
    model.parallelize(
        parallelism_context=context,
        precision=PrecisionConfig(dtype="float32", param_dtype="float32"),
        parallelism=ParallelismConfig(),
        local_compile=LocalCompileConfig(),
        activation_remat=remat,
        dump_folder=dump_folder,
    )
    with context.activate_spmd():
        model.to_empty(device="cuda")
        torch.manual_seed(0)
        model.init_states()
    return model


def _train_step(model, context):
    batch = _batch()
    num_tokens = torch.tensor(float(batch["labels"].numel()), device="cuda")
    with context.activate_spmd():
        inputs, labels, model_kwargs, _ = model.preprocess_inputs(
            batch, parallelism_context=context, parallelism=ParallelismConfig()
        )
    with context.activate_spmd(typechecking=True):
        spmd.assert_type(num_tokens, {"dp": spmd.R, "cp": spmd.R, "tp": spmd.I})
        loss_fn = CrossEntropyLoss.Config(global_vocab_size=_VOCAB).build()
        loss, _ = loss_fn(model(inputs, **model_kwargs), labels, num_tokens)
        with spmd.no_typecheck():
            loss.backward()
    return loss.detach()


def _set_bias(model):
    """A routing bias that changes which experts are chosen."""
    for layer in model.layers.values():
        if not hasattr(layer.feed_forward, "router"):
            continue
        bias = layer.feed_forward.expert_bias_E
        bias.copy_(torch.linspace(-0.2, 0.2, len(bias), device=bias.device))


@pytest.mark.parametrize("attn_backend", ["flex", "varlen"])
def test_moe_parallelize_one_device(parallelism_context, attn_backend, tmp_path):
    config = _config(attn_backend)
    model = _parallelize(config, parallelism_context, str(tmp_path))
    _set_bias(model)
    loss = _train_step(model, parallelism_context)

    # Reference: the same weights and bias, never parallelized.
    with torch.device("meta"):
        reference = config.build()
    reference.to_empty(device="cuda")
    reference.init_states()
    reference.load_state_dict({k: _full(v) for k, v in model.state_dict().items()})
    batch = _batch()
    positions = batch["positions"]
    logits = reference(
        batch["input"], positions, reference._get_attention_metadata(positions)
    )
    reference_loss, _ = CrossEntropyLoss.Config().build()(
        logits, batch["labels"], torch.tensor(48.0, device="cuda")
    )
    reference_loss.backward()

    torch.testing.assert_close(loss, reference_loss.detach())
    grads = {name: p.grad for name, p in model.named_parameters()}
    for name, p in reference.named_parameters():
        torch.testing.assert_close(_full(grads[name]), p.grad, msg=name)

    adapter = model.state_dict_adapter_cls(config, None)
    state_dict = model.state_dict()
    round_trip = adapter.from_hf(adapter.to_hf(state_dict))
    assert set(round_trip) == set(state_dict)
    for name, value in state_dict.items():
        torch.testing.assert_close(_full(round_trip[name]), _full(value))


def test_moe_activation_remat(parallelism_context, tmp_path):
    grads = []
    for remat in (None, FullActivationRematConfig()):
        model = _parallelize(_config(), parallelism_context, str(tmp_path), remat)
        _set_bias(model)
        _train_step(model, parallelism_context)
        grads.append({name: _full(p.grad) for name, p in model.named_parameters()})
    for name, grad in grads[0].items():
        torch.testing.assert_close(grads[1][name], grad, msg=name)
