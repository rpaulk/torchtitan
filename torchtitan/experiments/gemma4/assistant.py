"""Gemma 4 MTP drafter (HF ``Gemma4AssistantForCausalLM``), inference only.

A four-layer decoder whose layers all borrow K/V from the target model: the last K/V of
each layer type, as stored in :class:`SharedKVStates`. Its input is the target's last token
embedding concatenated with the target's last hidden state; it returns the next-token
logits and a hidden state in the target's width, which feeds the next drafting step.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import InnerAttention

from .flavors import _create_gemma4_config, _spec_from_hf
from .model import Gemma4Model, SharedKVStates, SLIDING
from .state_dict_adapter import Gemma4StateDictAdapter


class Gemma4DrafterInnerAttention(InnerAttention):
    """Non-causal SDPA over the target's K/V; sliding layers see the last window + 1 keys."""

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        sliding_window_size: int | None = None

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.sliding_window_size = config.sliding_window_size

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata: Any = None,
        scale: float | None = None,
        enable_gqa: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        del attention_metadata
        mask = None
        window = self.sliding_window_size
        keys = k_THK.shape[0]
        if window is not None and keys > window + 1:
            # A mask rather than sliced K/V, as HF does: the kernel rounds the same way.
            mask = torch.arange(keys, device=q_THK.device) >= keys - window - 1
            mask = mask.expand(1, 1, q_THK.shape[0], keys)
        q = q_THK.transpose(0, 1).unsqueeze(0)
        heads, kv_heads = q.shape[1], k_THK.shape[1]
        # As HF for one query token: unless SDPA's GQA path applies (no mask, head dim
        # up to 256), the query heads sharing a K/V head become the query sequence. A
        # different kernel rounds differently in bf16.
        fold = (
            q.shape[2] == 1
            and heads > kv_heads
            and (mask is not None or q.shape[3] > 256)
        )
        if fold:
            q = q.reshape(1, kv_heads, heads // kv_heads, q.shape[3])
        out = F.scaled_dot_product_attention(
            q,
            k_THK.transpose(0, 1).unsqueeze(0),
            v_THV.transpose(0, 1).unsqueeze(0),
            attn_mask=mask,
            scale=scale,
            enable_gqa=enable_gqa and not fold,
        )
        if fold:
            out = out.reshape(1, heads, 1, out.shape[3])
        return out.squeeze(0).transpose(0, 1)


class Gemma4DrafterModel(Gemma4Model):
    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4Model.Config):
        backbone_dim: int = 0
        # Ordered-embedding output (E2B, E4B): only tokens of the top clusters get logits.
        num_centroids: int | None = None
        centroid_top_k: int = 0

    def __init__(self, config: Config):
        super().__init__(config)
        self.pre_projection = nn.Linear(
            2 * config.backbone_dim, config.dim, bias=False
        )
        self.post_projection = nn.Linear(config.dim, config.backbone_dim, bias=False)
        self.centroid_top_k = config.centroid_top_k
        self.centroids = None
        if config.num_centroids is not None:
            self.centroids = nn.Linear(config.dim, config.num_centroids, bias=False)
            self.register_buffer(
                "token_ordering",
                torch.zeros(config.vocab_size, dtype=torch.long),
            )

    def forward(
        self,
        inputs_TD: torch.Tensor,
        positions: torch.Tensor,
        kv: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``kv`` maps a layer type to the target's ``(K, V)``, each ``[S, H, head_dim]``.

        Returns ``(logits, hidden state in the target's width)``.
        """
        shared = SharedKVStates()
        shared.by_layer_type.update(kv)
        h = self.pre_projection(inputs_TD)
        for layer in self.layers.values():
            h = layer(h, None, positions.reshape(-1), shared_kv_states=shared)
        h = self.norm(h)
        logits = self.lm_head(h) if self.centroids is None else self._ordered_logits(h)
        return logits, self.post_projection(h)

    def _ordered_logits(self, h: torch.Tensor) -> torch.Tensor:
        """HF Gemma4AssistantMaskedEmbedder."""
        top = torch.topk(self.centroids(h), k=self.centroid_top_k, dim=-1).indices
        clusters = self.token_ordering.view(self.centroids.out_features, -1)
        tokens = clusters[top].reshape(h.shape[0], -1)
        embeddings = self.lm_head.weight[tokens.reshape(-1)].view(
            1, h.shape[0], tokens.shape[1], h.shape[1]
        )
        selected = (h[None].unsqueeze(-2) @ embeddings.transpose(-1, -2)).squeeze(-2)
        out = torch.full(
            (h.shape[0], self.token_ordering.numel()),
            selected.min().item() - 1.0,
            dtype=h.dtype,
            device=h.device,
        )
        return out.scatter_(dim=-1, index=tokens, src=selected[0])


def build_assistant_config(
    hf_config: dict[str, Any], *, seq_len: int | None = None
) -> Gemma4DrafterModel.Config:
    """From a drafter checkpoint's ``config.json``."""
    text = hf_config["text_config"]
    base = _create_gemma4_config(
        **_spec_from_hf(text),
        attn_backend="sdpa",
        seq_len=seq_len or text["max_position_embeddings"],
        parallelism=ParallelismConfig(),
    )
    for layer in base.layers:
        attention = layer.attention
        window = text["sliding_window"] if attention.layer_type == SLIDING else None
        attention.inner_attention = Gemma4DrafterInnerAttention.Config(
            sliding_window_size=window,
            sharding_config=attention.inner_attention.sharding_config,
        )
    ordered = hf_config["use_ordered_embeddings"]
    return Gemma4DrafterModel.Config(
        **{f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.init and not f.name.startswith("_")},
        backbone_dim=hf_config["backbone_hidden_size"],
        num_centroids=hf_config["num_centroids"] if ordered else None,
        centroid_top_k=hf_config["centroid_intermediate_top_k"] if ordered else 0,
    )


def assistant_state_dict_from_hf(
    hf_state: dict[str, torch.Tensor], config: Gemma4DrafterModel.Config
) -> dict[str, torch.Tensor]:
    """HF drafter checkpoint -> :class:`Gemma4DrafterModel` names."""
    extra = {
        "pre_projection.weight": "pre_projection.weight",
        "post_projection.weight": "post_projection.weight",
        "masked_embedding.centroids.weight": "centroids.weight",
        "masked_embedding.token_ordering": "token_ordering",
    }
    text = {
        key.replace("model.", "model.language_model.", 1): value
        for key, value in hf_state.items()
        if key not in extra and key != "lm_head.weight"
    }
    state = Gemma4StateDictAdapter(config, None).from_hf(text)
    state.update({ours: hf_state[hf] for hf, ours in extra.items() if hf in hf_state})
    # Tied to the embedding.
    state["lm_head.weight"] = state["tok_embeddings.weight"]
    return state
