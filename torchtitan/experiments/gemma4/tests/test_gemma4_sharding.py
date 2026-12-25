# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Declarative sharding of the native Gemma 4 port.

The GPU tests run ``model.parallelize`` under SPMD type checking on one device.
The ``tp2`` cases use a fake process group: collectives do not communicate, so
they check SPMD types and shard shapes only, not numerics.
"""

import pytest
import spmd_types as spmd
import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.experiments.gemma4 import build_model_config, MODEL_FLAVORS
from torchtitan.experiments.gemma4.state_dict_adapter import Gemma4StateDictAdapter
from torchtitan.models.base.module import Module

DEBUG_FLAVORS = ["debugmodel", "debugmodel_moe"]


def _config(flavor, *, attn_backend="sdpa", **parallelism):
    return build_model_config(
        flavor,
        parallelism=ParallelismConfig(**parallelism),
        attn_backend=attn_backend,
        seq_len=64,
    )


@pytest.mark.parametrize("flavor", sorted(MODEL_FLAVORS))
def test_every_stateful_module_declares_sharding(flavor):
    with torch.device("meta"):
        model = _config(flavor).build()
    for fqn, module in model.named_modules():
        states = [name for name, _ in module.named_parameters(recurse=False)]
        states += [name for name, _ in module.named_buffers(recurse=False)]
        if not states:
            continue
        assert isinstance(module, Module), fqn
        assert module._sharding_config is not None, fqn
        assert set(states) <= set(module._sharding_config.state_shardings), fqn


@pytest.mark.parametrize(
    "flavor,tp", [("e2b", 2), ("e4b", 2), ("12b", 2), ("26b_a4b", 2), ("31b", 4)]
)
def test_tp_degrees_accepted(flavor, tp):
    _config(flavor, tensor_parallel_degree=tp)


@pytest.mark.parametrize(
    "flavor,parallelism",
    [
        # Global layers have 2 KV heads: neither divisible by 4 nor 1.
        ("26b_a4b", {"tensor_parallel_degree": 4}),
        # 8 query heads.
        ("e2b", {"tensor_parallel_degree": 16}),
        ("debugmodel", {"context_parallel_degree": 2}),
        ("debugmodel", {"pipeline_parallel_degree": 2}),
        ("debugmodel_moe", {"expert_parallel_degree": 2}),
    ],
)
def test_unsupported_parallelism_rejected(flavor, parallelism):
    with pytest.raises(ValueError):
        _config(flavor, **parallelism)


@pytest.fixture(scope="module")
def parallelism_context(request):
    """One context per world size: DTensor hands back the first mesh of a given
    layout it saw in the process, and FSDP rejects a second, equal one."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    world_size = request.param
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=world_size)
    context = ParallelismContext(
        dp_replicate=1,
        dp_shard=1,
        cp=1,
        tp=world_size,
        pp=1,
        ep=1,
        world_size=world_size,
        enable_sequence_parallel=False,
    )
    context.build_mesh()
    yield context
    dist.destroy_process_group()


def _parallelize(config, parallelism, context, dump_folder, remat=None):
    context.enable_sequence_parallel = parallelism.enable_sequence_parallel
    torch.manual_seed(0)
    with context.activate_spmd():
        with torch.device("meta"):
            model = config.build()
    model.parallelize(
        parallelism_context=context,
        precision=PrecisionConfig(dtype="float32", param_dtype="float32"),
        parallelism=parallelism,
        local_compile=LocalCompileConfig(),
        activation_remat=remat,
        dump_folder=dump_folder,
    )
    with context.activate_spmd():
        model.to_empty(device="cuda")
        torch.manual_seed(0)
        model.init_states()
    return model


def _batch():
    """Two packed documents."""
    tokens = torch.randint(0, 512, (48,), generator=torch.Generator().manual_seed(1))
    return {
        "input": tokens.cuda(),
        "labels": tokens.roll(-1).cuda(),
        "positions": torch.cat([torch.arange(20), torch.arange(28)]).cuda(),
    }


def _train_step(model, context, parallelism, *, chunked):
    """Scopes follow the trainer: forward and loss are type checked."""
    batch = _batch()
    num_tokens = torch.tensor(float(batch["labels"].numel()), device="cuda")
    with context.activate_spmd():
        inputs, labels, model_kwargs, _ = model.preprocess_inputs(
            batch, parallelism_context=context, parallelism=parallelism
        )
    with context.activate_spmd(typechecking=True):
        spmd.assert_type(num_tokens, {"dp": spmd.R, "cp": spmd.R, "tp": spmd.I})
        # The trainer also sets global_vocab_size, for vocab-sharded logits.
        cross_entropy = CrossEntropyLoss.Config(global_vocab_size=_config("debugmodel").vocab_size)
        if chunked:
            loss_fn = ChunkedLossWrapper.Config(
                num_chunks=2, loss_fn=cross_entropy
            ).build()
            loss_fn.set_lm_head(model.lm_head)
            model._skip_lm_head = True
        else:
            loss_fn = cross_entropy.build()
        loss, _ = loss_fn(model(inputs, **model_kwargs), labels, num_tokens)
        with spmd.no_typecheck():
            loss.backward()
    return loss.detach()


def _full(t):
    return t.full_tensor() if hasattr(t, "full_tensor") else t


@pytest.mark.parametrize("parallelism_context", [1], indirect=True)
@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("attn_backend", ["sdpa", "flex"])
@pytest.mark.parametrize("flavor", DEBUG_FLAVORS)
def test_parallelize_one_device(
    parallelism_context, flavor, attn_backend, chunked, tmp_path
):
    config = _config(flavor, attn_backend=attn_backend)
    parallelism = ParallelismConfig()
    context = parallelism_context
    model = _parallelize(config, parallelism, context, str(tmp_path))
    loss = _train_step(model, context, parallelism, chunked=chunked)

    # Reference: the same weights, never parallelized. Built like the model, so
    # the RoPE caches are computed on the GPU too.
    with torch.device("meta"):
        reference = config.build()
    reference.to_empty(device="cuda")
    reference.init_states()
    reference.load_state_dict({k: _full(v) for k, v in model.state_dict().items()})
    batch = _batch()
    logits = reference(batch["input"], positions=batch["positions"])
    reference_loss, _ = CrossEntropyLoss.Config().build()(
        logits, batch["labels"], torch.tensor(48.0, device="cuda")
    )
    reference_loss.backward()

    # Chunking sums the head gradients in another order; otherwise bitwise equal.
    tolerance = {} if chunked else {"rtol": 0.0, "atol": 0.0}
    torch.testing.assert_close(loss, reference_loss.detach(), **tolerance)
    grads = {name: p.grad for name, p in model.named_parameters()}
    for name, p in reference.named_parameters():
        assert (grads[name] is None) == (p.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(
                _full(grads[name]), p.grad, msg=name, **tolerance
            )

    adapter = Gemma4StateDictAdapter(config, None)
    state_dict = model.state_dict()
    round_trip = adapter.from_hf(adapter.to_hf(state_dict))
    assert set(round_trip) == set(state_dict)
    for name, value in state_dict.items():
        torch.testing.assert_close(_full(round_trip[name]), _full(value))


@pytest.mark.parametrize("parallelism_context", [2], indirect=True)
@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("sequence_parallel", [False, True])
@pytest.mark.parametrize("attn_backend", ["sdpa", "flex"])
@pytest.mark.parametrize("flavor", DEBUG_FLAVORS)
def test_parallelize_tp2_types(
    parallelism_context, flavor, attn_backend, sequence_parallel, chunked, tmp_path
):
    # debugmodel_moe's global layers have 1 KV head, so K/V are replicated there.
    parallelism = ParallelismConfig(
        tensor_parallel_degree=2, enable_sequence_parallel=sequence_parallel
    )
    config = build_model_config(
        flavor, parallelism=parallelism, attn_backend=attn_backend, seq_len=64
    )
    context = parallelism_context
    model = _parallelize(config, parallelism, context, str(tmp_path))
    _train_step(model, context, parallelism, chunked=chunked)

    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert p.grad.shape == p.shape, name
    layer = model.layers["2"].attention
    assert layer.layer_type == "global"
    # Parameters are DTensors over (dp_shard, tp); check this rank's shard.
    assert layer.qkv_linear.wq.weight.to_local().shape[0] == 4 * 32 // 2
    # 1 KV head is replicated; debugmodel's 2 KV heads are sharded.
    expected_k_rows = {"debugmodel": 2 * 32 // 2, "debugmodel_moe": 1 * 32}[flavor]
    assert layer.qkv_linear.wk.weight.to_local().shape[0] == expected_k_rows


@pytest.mark.parametrize("parallelism_context", [1], indirect=True)
@pytest.mark.parametrize("flavor", DEBUG_FLAVORS)
def test_parallelize_with_activation_remat(parallelism_context, flavor, tmp_path):
    """The recipes checkpoint every block; KV sharing must survive the replay."""
    config = _config(flavor)
    parallelism = ParallelismConfig()
    grads = []
    for remat in (None, FullActivationRematConfig()):
        context = parallelism_context
        model = _parallelize(
            config, parallelism, context, str(tmp_path), remat=remat
        )
        _train_step(model, context, parallelism, chunked=False)
        grads.append({name: _full(p.grad) for name, p in model.named_parameters()})
    for name, grad in grads[0].items():
        torch.testing.assert_close(grads[1][name], grad, msg=name)
