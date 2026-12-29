# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Jamba under ``model.parallelize`` on one device with SPMD type checking (GPU)."""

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
from torchtitan.models.jamba.flavors import make_model_config

_VOCAB = 512
_HF = dict(
    vocab_size=_VOCAB,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=1,
    attn_layer_period=2,
    attn_layer_offset=1,
    mamba_d_state=8,
    mamba_dt_rank=4,
    mamba_d_conv=4,
    mamba_expand=2,
    mamba_conv_bias=True,
    mamba_proj_bias=False,
    rms_norm_eps=1e-6,
    hidden_act="silu",
    initializer_range=0.02,
    pad_token_id=0,
    tie_word_embeddings=True,
)


_MOE = dict(
    num_experts=4, num_experts_per_tok=2, expert_layer_period=2, expert_layer_offset=1
)


def _config(attn_backend="flex", **overrides):
    return make_model_config(
        _HF | overrides, attn_backend, seq_len=64, parallelism=ParallelismConfig()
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


@pytest.mark.parametrize("moe", [{}, _MOE], ids=["dense", "moe"])
@pytest.mark.parametrize("attn_backend", ["flex", "varlen"])
def test_parallelize_one_device(parallelism_context, attn_backend, moe, tmp_path):
    config = _config(attn_backend, **moe)
    model = _parallelize(config, parallelism_context, str(tmp_path))
    loss = _train_step(model, parallelism_context)

    # Reference: the same weights, never parallelized.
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


@pytest.mark.parametrize("moe", [{}, _MOE], ids=["dense", "moe"])
def test_parallelize_with_activation_remat(parallelism_context, moe, tmp_path):
    grads = []
    for remat in (None, FullActivationRematConfig()):
        model = _parallelize(_config(**moe), parallelism_context, str(tmp_path), remat)
        _train_step(model, parallelism_context)
        grads.append({name: _full(p.grad) for name, p in model.named_parameters()})
    for name, grad in grads[0].items():
        torch.testing.assert_close(grads[1][name], grad, msg=name)


@pytest.mark.parametrize(
    "degree",
    ["tensor_parallel_degree", "context_parallel_degree", "expert_parallel_degree"],
)
def test_unsupported_parallelism_rejected(degree):
    model_config = _config()
    with torch.device("meta"):
        model = model_config.build()
    with pytest.raises(NotImplementedError):
        model.parallelize(
            parallelism_context=None,
            precision=PrecisionConfig(),
            parallelism=ParallelismConfig(**{degree: 2}),
            local_compile=LocalCompileConfig(),
            activation_remat=None,
            dump_folder="",
        )
