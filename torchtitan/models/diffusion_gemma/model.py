# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DiffusionGemma: transformers DiffusionGemmaForBlockDiffusion on the Gemma 4 model.

One set of weights is used twice. The *encoder* pass is Gemma 4: causal (global layers) or
sliding-window attention, image tokens attending to each other in both directions; it leaves each
layer's K/V behind. The *decoder* pass denoises a block of tokens (the canvas): every canvas token
attends to the whole canvas and, read-only, to the encoder's K/V (sliding layers: only the last
``window - 1`` of them). The decoder adds a self-conditioning block over the previous step's logits.

Attention masks are static-shaped, so hidden K/V need no slicing: keys a query must not see (padding,
tokens after the canvas block being trained) are masked.

Batch size 1, data parallelism (FSDP) only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import spmd_types as spmd
import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import FlexInnerAttention, InnerAttention
from torchtitan.models.common.attention.attention import (
    AuxRequest,
    create_attention_mask,
)
from torchtitan.models.common.decoder_sharding import dense_param_placement
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.gemma4.model import (
    Gemma4Attention,
    Gemma4LMHead,
    Gemma4Model,
    SLIDING,
)
from torchtitan.models.gemma4.multimodal import Gemma4MultimodalModel, image_block_ids
from .objective import diffusion_batch, rank_generator
from .state_dict_adapter import DiffusionGemmaStateDictAdapter


MIN_FLEX_QUERIES = 128
"""Shorter passes use SDPA: on ROCm, compiled FlexAttention has no valid kernel for the global
layers (head_dim 512, grouped KV heads) below one 128-token block (torch 2.17 dev)."""


UNMASKED = "unmasked"
CAUSAL_MASK = "causal"


class PrefixKV:
    """Per-layer encoder K/V, ``[tokens, kv_heads, head_dim]``.

    Deliberately not a dict: FSDP's forward hooks rebuild container arguments. Writes are keyed
    by layer, so activation checkpointing can replay an encoder layer.
    """

    def __init__(
        self, past: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None
    ) -> None:
        self.past = past or {}
        self.kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def length(self) -> int:
        kv = self.kv or self.past
        return next(iter(kv.values()))[0].shape[0] if kv else 0


class Encode:
    """Attention argument of the encoder pass: append to ``cache.past``."""

    def __init__(self, cache: PrefixKV) -> None:
        self.cache = cache

    def keys(self, layer: int, k: torch.Tensor, v: torch.Tensor, *, sliding: bool):
        del sliding  # the encoder's mask applies the window
        if layer in self.cache.past:
            past_k, past_v = self.cache.past[layer]
            k, v = torch.cat([past_k, k]), torch.cat([past_v, v])
        self.cache.kv[layer] = (k, v)
        return k, v


class Decode:
    """Attention argument of the decoder pass: read the encoder's K/V, write nothing.

    Sliding layers read only the prefix tokens ``sliding_index``, the ones HF's cache keeps.
    """

    def __init__(self, cache: PrefixKV, sliding_index: torch.Tensor | None) -> None:
        self.cache = cache
        self.sliding_index = sliding_index

    def keys(self, layer: int, k: torch.Tensor, v: torch.Tensor, *, sliding: bool):
        prefix_k, prefix_v = self.cache.kv[layer]
        if sliding and self.sliding_index is not None:
            prefix_k = prefix_k[self.sliding_index]
            prefix_v = prefix_v[self.sliding_index]
        return torch.cat([prefix_k, k]), torch.cat([prefix_v, v])


class DiffusionGemmaInnerAttention(InnerAttention):
    """FlexAttention or SDPA.

    ``attention_metadata`` is what ``attention_mask`` built (a BlockMask for flex, a ``[Q, K]``
    bool mask for SDPA), or, for SDPA, ``UNMASKED`` / ``CAUSAL_MASK``.

    As HF, SDPA gets no mask when ``is_causal`` or nothing suffices, and a mask always has one
    row per query: in bf16 on ROCm (torch 2.17 dev), SDPA with a ``[1, K]`` mask left to
    broadcast returns wrong values (17% relative error on this model's decoder).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        backend: Literal["flex", "sdpa"] = "flex"
        """"flex" or "sdpa"."""
        window: int | None = None
        """Sliding window of the layer; None for global layers."""

        @property
        def is_full_attention(self) -> bool:
            return self.window is None

    def __init__(self, config: Config) -> None:
        super().__init__()
        if config.backend not in ("flex", "sdpa"):
            raise ValueError(
                f"backend must be 'flex' or 'sdpa', got {config.backend!r}"
            )

    @spmd.no_typecheck()
    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata: Any,
        scale: float,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        q = q_THK.transpose(0, 1).unsqueeze(0)
        k = k_THK.transpose(0, 1).unsqueeze(0)
        v = v_THV.transpose(0, 1).unsqueeze(0)
        if isinstance(attention_metadata, (str, torch.Tensor)):
            mask = None if isinstance(attention_metadata, str) else attention_metadata
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                is_causal=mask is None
                and attention_metadata == CAUSAL_MASK
                and q.shape[2] > 1,
                scale=scale,
                enable_gqa=enable_gqa,
            )
        else:
            out, _ = FlexInnerAttention.compiled_flex_attn(
                q,
                k,
                v,
                score_mod=None,
                block_mask=attention_metadata,
                scale=scale,
                enable_gqa=enable_gqa,
                return_aux=AuxRequest(),
                kernel_options={},
            )
        return out.squeeze(0).transpose(0, 1)


class DiffusionGemmaAttention(Gemma4Attention):
    """Gemma 4 attention whose keys include the encoder pass's K/V."""

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4Attention.Config):
        layer_idx: int = 0

    def __init__(self, config: Config):
        super().__init__(config)
        self.layer_idx = config.layer_idx

    # pyrefly: ignore [bad-override]
    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: dict[str, Any],
        positions: torch.Tensor | None = None,
        shared_kv_states: Encode | Decode | None = None,
    ) -> torch.Tensor:
        assert shared_kv_states is not None and positions is not None
        xq, xk, xv = self.qkv_linear(x_TD)
        xq = self.q_norm(xq)
        if xv is None:  # full-attention layers: V is the raw K projection
            xv = xk
        # pyrefly: ignore [not-callable]
        xk = self.k_norm(xk)
        # pyrefly: ignore [not-callable]
        xv = self.v_norm(xv)
        xq, xk = self.rope(xq, xk, positions.reshape(-1))
        k, v = shared_kv_states.keys(
            self.layer_idx, xk, xv, sliding=self.layer_type == SLIDING
        )
        out = self.inner_attention(
            xq,
            k,
            v,
            attention_metadata=attention_metadata[self.layer_type],
            scale=self.scaling,
            enable_gqa=xq.shape[1] != k.shape[1],
        ).contiguous()
        return self.wo(out.view(out.shape[0], -1))


class SelfConditioning(Module):
    """HF DiffusionGemmaSelfConditioning: a gated MLP over the previous step's soft embeddings,
    added to the canvas embeddings, then a scaleless RMSNorm."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        pre_norm: RMSNorm.Config
        mlp: DenseFeedForward.Config
        post_norm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.pre_norm = config.pre_norm.build()
        self.mlp = config.mlp.build()
        self.post_norm = config.post_norm.build()

    def forward(self, inputs: torch.Tensor, signal: torch.Tensor) -> torch.Tensor:
        return self.post_norm(inputs + self.mlp(self.pre_norm(signal)))


class DiffusionGemmaLMHead(Gemma4LMHead):
    """HF casts the logits to fp32 before soft-capping them."""

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4LMHead.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        logits = Linear.forward(self, input).float()
        if self.softcapping is None:
            return logits
        return torch.tanh(logits / self.softcapping) * self.softcapping


def _uses_flex(backend: str, num_queries: int) -> bool:
    return backend == "flex" and num_queries >= MIN_FLEX_QUERIES


def attention_mask(
    mask_fn: Callable,
    num_queries: int,
    num_keys: int,
    *,
    backend: str,
    device: torch.device,
) -> Any:
    """The mask ``mask_fn(q_idx, kv_idx)`` in the form the backend takes."""
    if not _uses_flex(backend, num_queries):
        q = torch.arange(num_queries, device=device)[:, None]
        kv = torch.arange(num_keys, device=device)[None, :]
        # One row per query, also when mask_fn ignores q_idx: see DiffusionGemmaInnerAttention.
        return mask_fn(q, kv).expand(num_queries, num_keys)

    def mask_mod(b, h, q_idx, kv_idx):
        return mask_fn(q_idx, kv_idx)

    return create_attention_mask(
        mask_mod, 1, None, num_queries, num_keys, device=device
    )


class DiffusionGemmaModel(Gemma4MultimodalModel):
    """``forward`` follows HF DiffusionGemmaForBlockDiffusion.forward; with ``canvas_ids`` given
    by ``preprocess_inputs`` it runs the training pass instead."""

    state_dict_adapter_cls = DiffusionGemmaStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4MultimodalModel.Config):
        self_conditioning: SelfConditioning.Config
        canvas_length: int = 256
        eos_token_id: int = 1
        """Fills the training canvas past the end of the response."""

        # pyrefly: ignore [bad-override]
        def build_flops_estimator(self, model: Any, *, seq_len: int):
            """The text decoder's estimate for one pass over the conversation; the canvas
            passes and the vision encoder are not counted."""
            return Gemma4Model.Config.build_flops_estimator(
                self, model, seq_len=seq_len
            )

    def __init__(self, config: Config):
        super().__init__(config)
        self.self_conditioning = config.self_conditioning.build()
        self.canvas_length = config.canvas_length
        self.eos_token_id = config.eos_token_id
        self.global_vocab_size = config.vocab_size
        inner = {
            # pyrefly: ignore [missing-attribute]
            layer.attention.layer_type: layer.attention.inner_attention
            for layer in config.layers
        }
        # pyrefly: ignore [missing-attribute]
        self.backends = {kind: cfg.backend for kind, cfg in inner.items()}
        # pyrefly: ignore [missing-attribute]
        self.window = inner[SLIDING].window if SLIDING in inner else None
        self._generator: torch.Generator | None = None

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> "DiffusionGemmaModel":
        check_parallelism(parallelism)
        return super().parallelize(
            parallelism_context=parallelism_context,
            precision=precision,
            parallelism=parallelism,
            local_compile=local_compile,
            activation_remat=activation_remat,
            dump_folder=dump_folder,
        )

    def _parallelize(self, parallelism_context: Any) -> None:
        super()._parallelize(parallelism_context)
        # The Gemma 4 vision modules declare no sharding (that model was inference only), and
        # FSDP needs every parameter on the mesh: place them as the norm weights are.
        for part in (self.vision_encoder, self.vision_projector):
            for module in part.modules():
                for name, param in list(module._parameters.items()):
                    if param is not None and not isinstance(param, DTensor):
                        # pyrefly: ignore [not-callable]
                        module._spmd_distribute_state(
                            parallelism_context,
                            name,
                            param,
                            dense_param_placement(tp=spmd.I),
                            is_param=True,
                        )

    def _remat_block_container_fqns(self) -> list[str]:
        # The vision tower's blocks sit one level deeper than MultimodalModel expects.
        return ["vision_encoder.encoder.layers", "layers"]

    # ---- the two passes -------------------------------------------------------------------

    def _run_layers(
        self,
        h: torch.Tensor,
        masks: dict[str, Any],
        positions: torch.Tensor,
        kv: Encode | Decode,
    ) -> torch.Tensor:
        for layer in self.layers.values():
            h = layer(h, masks, positions, shared_kv_states=kv)
        return self.norm(h)

    def embed(
        self,
        tokens_T: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Token embeddings, image placeholders overwritten by the image features."""
        h = self._embed_tokens(tokens_T)
        image = tokens_T == self.image_token_id
        if pixel_values is not None:
            # pyrefly: ignore [bad-argument-type]
            features = self._vision_features(pixel_values, image_position_ids)
            h = self._scatter(h, image, features, "image")
        return h

    def encode(
        self,
        tokens: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        past: PrefixKV | None = None,
        pixel_values: torch.Tensor | None = None,
        image_position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, PrefixKV]:
        """HF encoder: normed hidden states of ``tokens`` and the K/V of ``past + tokens``."""
        tokens_T = self._flatten_tokens(tokens)
        offset = 0 if past is None else past.length
        num = tokens_T.shape[0]
        if positions is None:
            positions = offset + torch.arange(num, device=tokens_T.device)
        # Generated tokens may include the image id (HF embeds it as any token); in a
        # prompt it needs pixels.
        if (
            past is None
            and pixel_values is None
            and bool((tokens_T == self.image_token_id).any())
        ):
            raise ValueError("image placeholders without pixel_values")
        h = self.embed(tokens_T, pixel_values, image_position_ids)
        image = tokens_T == self.image_token_id
        if offset:
            # Past images were attended to when they were new; new tokens look back causally.
            image = F.pad(image, (offset, 0))
        blocks = None
        if pixel_values is not None:
            blocks = image_block_ids(image, torch.zeros_like(image, dtype=torch.int32))
        masks = {}
        for kind, backend in self.backends.items():
            window = self.window if kind == SLIDING else None
            plain_causal = (
                offset == 0 and blocks is None and (window is None or num < window)
            )
            if plain_causal and not _uses_flex(backend, num):
                masks[kind] = CAUSAL_MASK
                continue
            masks[kind] = attention_mask(
                self._encoder_mask_fn(offset, blocks, window),
                num,
                offset + num,
                backend=backend,
                device=tokens_T.device,
            )
        cache = PrefixKV(None if past is None else past.kv)
        hidden = self._run_layers(h, masks, positions.reshape(-1), Encode(cache))
        return hidden, cache

    @staticmethod
    def _encoder_mask_fn(
        offset: int, blocks: torch.Tensor | None, window: int | None
    ) -> Callable:
        """Causal and windowed, or both tokens in the same image (HF block_sequence_ids)."""

        def mask_fn(q_idx, kv_idx):
            q_pos = q_idx + offset
            mask = kv_idx <= q_pos
            if window is not None:
                mask = mask & (q_pos - kv_idx < window)
            if blocks is not None:
                mask = mask | (
                    (blocks[q_pos] == blocks[kv_idx]) & (blocks[kv_idx] >= 0)
                )
            return mask

        return mask_fn

    def soft_embeddings(self, logits: torch.Tensor) -> torch.Tensor:
        """The embedding expected under softmax(logits), ``[canvas, dim]``."""
        weight = self.tok_embeddings.weight
        probs = logits.softmax(dim=-1, dtype=torch.float32).to(weight.dtype)
        return torch.matmul(probs, weight) * torch.full(
            (), self.embed_scale, dtype=weight.dtype, device=weight.device
        )

    def decode(
        self,
        canvas_ids: torch.Tensor,
        cache: PrefixKV,
        *,
        positions: torch.Tensor | None = None,
        self_conditioning_logits: torch.Tensor | None = None,
        self_conditioning_mask: torch.Tensor | bool | None = None,
        prefix_mask: torch.Tensor | None = None,
        prefix_length: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """HF decoder: canvas logits ``[canvas, vocab]``, fp32 and soft-capped.

        ``prefix_length`` is the number of real (not padding) tokens the encoder cached, and
        ``prefix_mask`` hides some of them from the canvas.
        """
        canvas_T = self._flatten_tokens(canvas_ids)
        device = canvas_T.device
        num, cached = canvas_T.shape[0], cache.length
        real = cached if prefix_length is None else prefix_length
        if positions is None:
            positions = real + torch.arange(num, device=device)
        # Without either argument nothing is hidden (known without reading a tensor).
        all_visible = prefix_mask is None and prefix_length is None
        if prefix_mask is None:
            prefix_mask = torch.arange(cached, device=device) < real
        h = self._embed_tokens(canvas_T)
        if self_conditioning_logits is None:
            signal = torch.zeros_like(h)
        else:
            signal = self.soft_embeddings(self_conditioning_logits.reshape(num, -1))
            if self_conditioning_mask is not None:
                signal = signal * torch.as_tensor(
                    self_conditioning_mask, device=device
                ).to(signal.dtype)
        h = self.self_conditioning(h, signal)

        # HF's sliding cache holds the last window - 1 tokens of the prefix. The size is
        # fixed by the cache's, so padding only moves where it starts.
        sliding_index = None
        # pyrefly: ignore [unsupported-operation]
        if self.window is not None and cached > self.window - 1:
            # pyrefly: ignore [unsupported-operation]
            start = torch.as_tensor(real - (self.window - 1), device=device).clamp(
                min=0
            )
            # pyrefly: ignore [unsupported-operation]
            sliding_index = start + torch.arange(self.window - 1, device=device)

        masks = {}
        for kind, backend in self.backends.items():
            prefix = prefix_mask
            if kind == SLIDING and sliding_index is not None:
                prefix = prefix_mask[sliding_index]
            if all_visible and not _uses_flex(backend, num):
                masks[kind] = UNMASKED
                continue
            visible = F.pad(prefix, (0, num), value=True)
            masks[kind] = attention_mask(
                lambda q_idx, kv_idx, visible=visible: visible[kv_idx],
                num,
                visible.shape[0],
                backend=backend,
                device=device,
            )
        h = self._run_layers(
            h, masks, positions.reshape(-1), Decode(cache, sliding_index)
        )
        return self.lm_head(h)

    # pyrefly: ignore [bad-override]
    def forward(
        self,
        tokens: torch.Tensor,
        *,
        canvas_ids: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_position_ids: torch.Tensor | None = None,
        self_conditioning_logits: torch.Tensor | None = None,
        cutoff: int | torch.Tensor | None = None,
        prefix_length: int | torch.Tensor | None = None,
        self_conditioning: bool | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Without ``self_conditioning``: canvas logits ``[canvas, vocab]``, as HF forward.

        With it (training): ``[1, len(tokens) + canvas, vocab]``, the encoder's logits (for the
        autoregressive loss) followed by the canvas's. A first pass without gradients supplies
        the self-conditioning logits, used when ``self_conditioning`` is true. The canvas
        sees the first ``cutoff`` of the ``prefix_length`` real tokens.
        """
        if canvas_ids is None:
            raise ValueError("DiffusionGemma needs canvas_ids")
        hidden, cache = self.encode(
            tokens, pixel_values=pixel_values, image_position_ids=image_position_ids
        )
        if self_conditioning is None:
            return self.decode(
                canvas_ids, cache, self_conditioning_logits=self_conditioning_logits
            )

        assert cutoff is not None and prefix_length is not None
        device = hidden.device
        kwargs = dict(
            positions=cutoff + torch.arange(canvas_ids.numel(), device=device),
            prefix_mask=torch.arange(cache.length, device=device) < cutoff,
            prefix_length=prefix_length,
        )
        with torch.no_grad():
            first = self.decode(canvas_ids, cache, **kwargs)
        logits = self.decode(
            canvas_ids,
            cache,
            self_conditioning_logits=first,
            self_conditioning_mask=self_conditioning,
            **kwargs,
        )
        return torch.cat([self.lm_head(hidden), logits]).unsqueeze(0)

    # ---- training -------------------------------------------------------------------------

    def preprocess_inputs(
        self,
        input_dict: dict[str, Any],
        *,
        parallelism_context: Any,
        parallelism: ParallelismConfig,
        max_num_documents: int | None = None,
        global_routing_token_counts: torch.Tensor | None = None,
        **kwargs: Any,
    ):
        """Turn one packed-token microbatch (one conversation) into the diffusion objective."""
        del parallelism_context, parallelism, max_num_documents, kwargs
        del global_routing_token_counts
        if self._generator is None:
            self._generator = rank_generator(input_dict["input"].device)
        batch = diffusion_batch(
            input_dict["input"],
            input_dict["labels"],
            input_dict["positions"],
            input_dict["padding_mask"],
            canvas_length=self.canvas_length,
            vocab_size=self.global_vocab_size,
            eos_token_id=self.eos_token_id,
            generator=self._generator,
        )
        model_kwargs = dict(
            canvas_ids=batch.canvas_ids,
            # Tensors: a captured graph would bake Python numbers in.
            cutoff=torch.tensor(batch.cutoff, device=batch.tokens.device),
            prefix_length=torch.tensor(batch.length, device=batch.tokens.device),
            self_conditioning=batch.self_conditioning,
        )
        return batch.tokens, batch.labels, model_kwargs, {}


__all__ = [
    "Decode",
    "DiffusionGemmaAttention",
    "DiffusionGemmaInnerAttention",
    "DiffusionGemmaLMHead",
    "DiffusionGemmaModel",
    "Encode",
    "PrefixKV",
    "SelfConditioning",
]


def check_parallelism(parallelism: ParallelismConfig) -> None:
    """Only data parallelism is supported. Sequence parallelism needs TP."""
    for name in ("tensor", "expert", "context", "pipeline"):
        if getattr(parallelism, f"{name}_parallel_degree") > 1:
            raise ValueError(f"DiffusionGemma does not support {name} parallelism yet")
