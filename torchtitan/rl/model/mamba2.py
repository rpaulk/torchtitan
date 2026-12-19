# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""vLLM paged-cache adapter for a TorchTitan Mamba-2 mixer (Nemotron-H).

The enclosing ``Mamba2Mixer`` owns all parameters and projections; this module
replaces its ``InnerMamba2`` (causal conv + SSM scan) inside the generator and
runs vLLM's own Mamba-2 kernels against vLLM's paged conv/SSM state, following
``vllm.model_executor.layers.mamba.mamba_mixer2.MambaMixer2.conv_ssm_forward``.

Scope:
* The Mamba mixer is not tensor-parallel in TorchTitan (every TP rank holds
  all heads), so the state cache is sized for the full head count.
* Prefix caching in ``mamba_cache_mode="all"`` and speculative decoding are
  not supported and raise.
* dt is clamped to ``[dt_min, dt_max]`` after softplus, matching the trainer.
"""

from dataclasses import dataclass

import torch

from torchtitan.models.common.decoder import Decoder
from torchtitan.protocols.module import Module
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    is_conv_state_dim_first,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.mamba.ops.ssd_combined import (
    mamba_chunk_scan_combined_varlen,
)
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import selective_state_update
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.mamba2_attn import (
    Mamba2AttentionBackend,
    Mamba2AttentionMetadata,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

# TorchTitan's Mamba mixer is replicated across TP ranks.
_MAMBA_TP_SIZE = 1


class VLLMInnerMamba2(Module, MambaBase):
    """Paged-cache replacement for ``nemotron35.mamba.InnerMamba2``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        layer_idx: int
        num_heads: int
        head_dim: int
        n_groups: int
        state_dim: int
        conv_kernel_size: int
        chunk_size: int = 128
        dt_min: float = 0.001
        dt_max: float = float("inf")

    def __init__(self, config: Config) -> None:
        super().__init__()
        vllm_config = get_current_vllm_config()
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        spec = vllm_config.speculative_config
        if spec is not None and spec.num_speculative_tokens:
            raise ValueError("VLLMInnerMamba2 does not support speculative decoding.")
        if self.cache_config.mamba_cache_mode == "all":
            raise ValueError(
                "VLLMInnerMamba2 does not support mamba_cache_mode='all' "
                "(Mamba prefix caching)."
            )

        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.n_groups = config.n_groups
        self.state_dim = config.state_dim
        self.conv_kernel_size = config.conv_kernel_size
        self.chunk_size = config.chunk_size
        self.dt_limit = (config.dt_min, config.dt_max)
        self.intermediate_size = config.num_heads * config.head_dim

        # vLLM populates this via the KV-cache allocator: (conv_state, ssm_state).
        self.kv_cache = (torch.tensor([]), torch.tensor([]))

        self.prefix = f"model.layers.{config.layer_idx}.mamba"
        ctx = vllm_config.compilation_config.static_forward_context
        if self.prefix in ctx:
            raise ValueError(f"Duplicate Mamba layer name: {self.prefix}")
        ctx[self.prefix] = self

    # -- MambaBase interface ---------------------------------------------------

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Mamba2AttentionBackend

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.MAMBA2

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.mamba2_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        return MambaStateShapeCalculator.mamba2_state_shape(
            _MAMBA_TP_SIZE,
            self.intermediate_size,
            self.n_groups,
            self.num_heads,
            self.head_dim,
            self.state_dim,
            self.conv_kernel_size,
        )

    # -- compute ---------------------------------------------------------------

    def _split_xbc(self, xbc: torch.Tensor):
        gs = self.n_groups * self.state_dim
        return torch.split(xbc, [self.intermediate_size, gs, gs], dim=-1)

    def forward(
        self,
        x_bc: torch.Tensor,
        dt: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        dt_bias: torch.Tensor,
        A_log: torch.Tensor,
        D: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Same contract as ``InnerMamba2``; ``positions`` is unused (vLLM
        metadata carries the sequence boundaries)."""
        del positions
        squeeze = x_bc.dim() == 3
        if squeeze:
            assert x_bc.shape[0] == 1, "vLLM passes flattened tokens"
            x_bc, dt = x_bc[0], dt[0]
        num_tokens = x_bc.shape[0]
        # Padded rows must stay defined across graph replays.
        output = x_bc.new_zeros(num_tokens, self.intermediate_size)
        self._forward(
            x_bc, dt, conv_weight.squeeze(1), conv_bias, dt_bias, A_log, D, output
        )
        return output.unsqueeze(0) if squeeze else output

    def _forward(self, x_bc, dt, conv_w, conv_b, dt_bias, A_log, D, output) -> None:
        raw = get_forward_context().attn_metadata
        if raw is None:  # profiling / warmup run
            return
        md = raw[self.prefix]
        assert isinstance(md, Mamba2AttentionMetadata)

        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self.kv_cache[1]
        A = -torch.exp(A_log.float())
        n_dec, n_pre = md.num_decode_tokens, md.num_prefill_tokens
        n_act = n_dec + n_pre
        xbc_d, xbc_p = torch.split(x_bc[:n_act], [n_dec, n_pre], dim=0)
        dt_d, dt_p = torch.split(dt[:n_act], [n_dec, n_pre], dim=0)
        out_d, out_p = torch.split(output[:n_act], [n_dec, n_pre], dim=0)

        if md.num_prefills > 0:
            xbc_p = causal_conv1d_fn(
                xbc_p.transpose(0, 1),
                conv_w,
                conv_b,
                activation="silu",
                conv_states=conv_state,
                has_initial_state=md.has_initial_states_p,
                cache_indices=md.state_indices_tensor_p,
                metadata=md,
                query_start_loc=md.query_start_loc_p,
            ).transpose(0, 1)[:n_pre]
            hs_p, B_p, C_p = self._split_xbc(xbc_p)
            initial_states = None
            if md.has_initial_states_p is not None and md.prep_initial_states:
                initial_states = torch.where(
                    md.has_initial_states_p[:, None, None, None],
                    ssm_state[md.state_indices_tensor_p],
                    0,
                )
            varlen_states = mamba_chunk_scan_combined_varlen(
                hs_p.view(n_pre, self.num_heads, self.head_dim),
                dt_p,
                A,
                B_p.view(n_pre, self.n_groups, -1),
                C_p.view(n_pre, self.n_groups, -1),
                chunk_size=md.chunk_size,
                D=D,
                z=None,
                dt_bias=dt_bias,
                seq_idx=md.seq_idx_p,
                cu_seqlens=md.query_start_loc_p,
                cu_chunk_seqlens=md.cu_chunk_seqlen_p,
                last_chunk_indices=md.last_chunk_indices_p,
                initial_states=initial_states,
                dt_softplus=True,
                dt_limit=self.dt_limit,
                out=out_p.view(n_pre, -1, self.head_dim),
                state_dtype=ssm_state.dtype,
            )
            ssm_state[md.state_indices_tensor_p] = varlen_states

        if md.num_decodes > 0:
            idx = md.state_indices_tensor_d
            xbc_d = causal_conv1d_update(
                xbc_d,
                conv_state,
                conv_w,
                conv_b,
                "silu",
                conv_state_indices=idx,
                query_start_loc=md.query_start_loc_d,
                max_query_len=idx.size(-1),
            )
            hs_d, B_d, C_d = self._split_xbc(xbc_d)
            P, N = self.head_dim, self.state_dim
            # selective_state_update has no dt clamp, so apply bias, softplus
            # and the trainer's clamp here and hand the kernel final dt.
            dt_d = torch.nn.functional.softplus(dt_d.float() + dt_bias.float())
            dt_d = dt_d.clamp(min=self.dt_limit[0], max=self.dt_limit[1]).to(xbc_d.dtype)
            selective_state_update(
                ssm_state,
                hs_d.view(-1, self.num_heads, P),
                dt_d[:, :, None].expand(-1, -1, P),
                A[:, None, None].expand(-1, P, N).to(torch.float32),
                B_d.view(-1, self.n_groups, N),
                C_d.view(-1, self.n_groups, N),
                D[:, None].expand(-1, P),
                torch.zeros_like(dt_bias)[:, None].expand(-1, P),
                dt_softplus=False,
                state_batch_indices=idx,
                dst_state_batch_indices=idx,
                out=out_d.view(n_dec, -1, P),
                cu_seqlens=md.query_start_loc_d,
            )


def maybe_configure_mamba2_hybrid_model(
    model_cls: type, model_config: Decoder.Config
) -> None:
    """Attach vLLM's hybrid-state interface when the model has Mamba-2 layers."""
    mambas = [
        layer.mamba
        for layer in model_config.layers
        if getattr(layer, "mamba", None) is not None
    ]
    if not mambas:
        return
    shapes = {
        (m.num_heads, m.head_dim, m.n_groups, m.state_dim, m.conv1d.kernel_size)
        for m in mambas
    }
    if len(shapes) != 1:
        raise ValueError(f"All Mamba-2 layers must share a state shape, got {shapes}")
    ((heads, head_dim, n_groups, state_dim, conv_k),) = shapes

    def get_state_shape(cls, vllm_config):
        return MambaStateShapeCalculator.mamba2_state_shape(
            _MAMBA_TP_SIZE, heads * head_dim, n_groups, heads, head_dim, state_dim, conv_k
        )

    def get_state_dtype(cls, vllm_config):
        return MambaStateDtypeCalculator.mamba2_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    def get_state_copy_func(cls):
        return MambaStateCopyFuncCalculator.mamba2_state_copy_func()

    def get_state_copy_funcs(cls, mamba_types):
        funcs = cls.get_mamba_state_copy_func()
        return {t: funcs for t in mamba_types}

    model_cls.is_hybrid = True
    model_cls.get_mamba_state_shape_from_config = classmethod(get_state_shape)
    model_cls.get_mamba_state_dtype_from_config = classmethod(get_state_dtype)
    model_cls.get_mamba_state_copy_func = classmethod(get_state_copy_func)
    model_cls.get_mamba_state_copy_funcs = classmethod(get_state_copy_funcs)
