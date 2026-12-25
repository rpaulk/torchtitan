# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma-4-specific sharding configs; the shared ones are in models/common."""

import spmd_types as spmd

from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common.decoder_sharding import (
    dense_param_placement,
    inner_attention_local_spmd_sharding_config,
    residual_activation_placement,
)


def replicate_kv_heads(*, n_kv_heads: int, tp: int) -> bool:
    """Whether a layer replicates K/V across TP instead of sharding its KV heads."""
    if n_kv_heads % tp == 0:
        return False
    if n_kv_heads == 1:
        return True
    raise ValueError(
        f"tensor parallel degree ({tp}) must divide n_kv_heads ({n_kv_heads}) "
        "unless n_kv_heads is 1"
    )


def unsharded_state_sharding_config(*names: str, enable_sp: bool) -> ShardingConfig:
    """States that are whole on every TP rank, placed like a norm weight.

    Under sequence parallelism each rank sees different tokens, so the gradient
    is partial (Replicate); otherwise every rank computes the same one.
    """
    placement = dense_param_placement(tp=spmd.R if enable_sp else spmd.I)
    return ShardingConfig(state_shardings={name: placement for name in names})


def unsharded_module_sharding_config(
    *names: str, inputs: tuple[str, ...], enable_sp: bool
) -> ShardingConfig:
    """A module that computes on the residual layout without TP collectives."""
    layout = residual_activation_placement(enable_sp=enable_sp)
    return ShardingConfig(
        state_shardings=unsharded_state_sharding_config(
            *names, enable_sp=enable_sp
        ).state_shardings,
        input_shardings={name: layout for name in inputs},
        output_shardings=layout,
    )


def moe_sharding_config(*, enable_sp: bool) -> ShardingConfig:
    """The MoE: router and dispatch run on local tensors because routing is data
    dependent. The experts are unsharded (the grouped weights declare their own
    state).

    TODO: expert parallelism.
    """
    config = unsharded_module_sharding_config(
        "scale",
        "per_expert_scale",
        inputs=("x", "residual"),
        enable_sp=enable_sp,
    )
    config.local_spmd = True
    return config


def _whole_kv_placement(tp: spmd.PerMeshAxisSpmdType) -> spmd.SpmdType:
    """``(tokens, heads, dim)`` K/V that every TP rank holds whole."""
    return spmd.SpmdType(
        {"dp": spmd.V, "cp": spmd.V, "tp": tp},
        partition_spec=spmd.PartitionSpec(("dp", "cp"), None, None),
    )


def invariant_kv_activation_placement() -> spmd.SpmdType:
    """Replicated K/V as projected, before they meet the sharded query heads."""
    return _whole_kv_placement(spmd.I)


def replicated_kv_inner_attention_sharding_config() -> ShardingConfig:
    """Inner attention whose queries are sharded on heads but K/V are replicated."""
    config = inner_attention_local_spmd_sharding_config()
    assert config.input_shardings is not None
    layout = _whole_kv_placement(spmd.R)
    config.input_shardings.update(k_THK=layout, v_THV=layout)
    return config
