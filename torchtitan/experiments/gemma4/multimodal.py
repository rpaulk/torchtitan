# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma 4 with vision (all sizes) and audio (E2B, E4B, 12B): HF Gemma4(Unified)ForConditionalGeneration.

``tokens`` carry one placeholder id per soft token. Placeholders are embedded as the pad token (which
also feeds PLE), then overwritten by the encoder outputs, unscaled, in order. On 12B, 26B-A4B and 31B,
the tokens of one image additionally attend to each other in both directions.

Inference and forward/backward only: one device, no tensor/sequence parallelism, SDPA attention with a
dense [T, T] mask. Not wired into the CPT/SFT/RL data pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import spmd_types as spmd
import torch
import torch.nn.functional as F

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.multimodal import MultimodalModel

from .audio_encoder import Gemma4AudioEncoder
from .flavors import build_model_config, load_hf_config
from .mm_layers import MultimodalProjector
from .model import GLOBAL, Gemma4Model, Gemma4SDPAInnerAttention
from .mm_state_dict_adapter import Gemma4MultimodalStateDictAdapter
from .vision_encoder import Gemma4VisionEmbedder, Gemma4VisionEncoder

IMAGE_TOKEN_ID = 258880
AUDIO_TOKEN_ID = 258881
VIDEO_TOKEN_ID = 258884
PAD_TOKEN_ID = 0

# How image tokens attend to each other.
CAUSAL = "causal"  # E2B, E4B
SLIDING_BIDIRECTIONAL = "sliding"  # 26B-A4B, 31B: sliding layers only
ALL_BIDIRECTIONAL = "all"  # 12B (gemma4_unified): every layer


class Gemma4MultimodalSDPAInnerAttention(Gemma4SDPAInnerAttention):
    """Adds image blocks. Metadata is ``[2, T]``: document ids, then block ids (-1 = text)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4SDPAInnerAttention.Config):
        bidirectional_blocks: bool = False

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.bidirectional_blocks = config.bidirectional_blocks

    @spmd.no_typecheck()
    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata: torch.Tensor,
        scale: float | None = None,
        enable_gqa: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        doc, block = attention_metadata.to(q_THK.device)
        idx = torch.arange(q_THK.shape[0], device=q_THK.device)
        mask = idx[:, None] >= idx[None, :]
        if self.sliding_window_size is not None:
            mask = mask & (idx[:, None] - idx[None, :] < self.sliding_window_size)
        if self.bidirectional_blocks:
            same = (block[:, None] == block[None, :]) & (block[:, None] >= 0)
            # gemma4 applies the window on top of the blocks; gemma4_unified does not
            # (identical in practice: an image is far shorter than the window).
            if self.sliding_window_size is not None:
                same = same & (
                    idx[:, None] - idx[None, :] < self.sliding_window_size
                )
            mask = mask | same
        mask = mask & (doc[:, None] == doc[None, :])
        out = F.scaled_dot_product_attention(
            q_THK.transpose(0, 1).unsqueeze(0),
            k_THK.transpose(0, 1).unsqueeze(0),
            v_THV.transpose(0, 1).unsqueeze(0),
            attn_mask=mask,
            scale=scale,
            enable_gqa=enable_gqa,
        )
        return out.squeeze(0).transpose(0, 1)


def image_block_ids(vision: torch.Tensor, documents: torch.Tensor) -> torch.Tensor:
    """Number each contiguous run of image/video tokens; -1 elsewhere."""
    starts = vision.clone()
    starts[1:] &= ~vision[:-1] | (documents[1:] != documents[:-1])
    return torch.where(vision, torch.cumsum(starts.int(), 0) - 1, -1)


class Gemma4MultimodalModel(Gemma4Model, MultimodalModel):
    """Gemma 4 text decoder plus the vision and audio encoders of one size."""

    state_dict_adapter_cls = Gemma4MultimodalStateDictAdapter
    multimodal_encoder_fqns = ("vision_encoder", "audio_encoder")

    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4Model.Config, MultimodalModel.Config):
        vision_encoder: Gemma4VisionEncoder.Config | Gemma4VisionEmbedder.Config
        audio_encoder: Gemma4AudioEncoder.Config | None = None
        # Input widths of the projectors into the text model.
        vision_dim: int
        audio_dim: int | None = None  # set without an audio_encoder for 12B
        unified: bool = False
        image_attention: str = CAUSAL
        image_token_id: int = IMAGE_TOKEN_ID
        audio_token_id: int = AUDIO_TOKEN_ID
        video_token_id: int = VIDEO_TOKEN_ID

    def __init__(self, config: Config):
        super().__init__(config)
        self.image_token_id = config.image_token_id
        self.audio_token_id = config.audio_token_id
        self.video_token_id = config.video_token_id
        self.vision_encoder = config.vision_encoder.build()
        self.vision_projector = MultimodalProjector(
            config.vision_dim, config.dim, cast_input=config.unified
        )
        self.audio_encoder = (
            None if config.audio_encoder is None else config.audio_encoder.build()
        )
        self.audio_projector = (
            None
            if config.audio_dim is None
            else MultimodalProjector(
                config.audio_dim, config.dim, cast_input=config.unified
            )
        )

    def _vision_features(
        self, pixel_values: torch.Tensor, image_position_ids: torch.Tensor
    ) -> torch.Tensor:
        features = self.vision_projector(
            self.vision_encoder(pixel_values, image_position_ids)
        )
        if isinstance(self.vision_encoder, Gemma4VisionEmbedder):  # still padded
            features = features[(image_position_ids != -1).all(dim=-1)]
        return features

    def _audio_features(
        self, input_features: torch.Tensor, input_features_mask: torch.Tensor
    ) -> torch.Tensor:
        if self.audio_projector is None:
            raise ValueError("this Gemma 4 size has no audio input")
        if self.audio_encoder is None:  # 12B: raw waveform frames
            tokens, valid = input_features, input_features_mask.bool()
        else:
            tokens, valid = self.audio_encoder(input_features, input_features_mask)
        return self.audio_projector(tokens)[valid]

    @staticmethod
    def _scatter(
        h: torch.Tensor, mask: torch.Tensor, features: torch.Tensor, name: str
    ) -> torch.Tensor:
        n_slots = int(mask.sum())
        if n_slots != features.shape[0]:
            raise ValueError(
                f"{name}: {features.shape[0]} soft tokens for {n_slots} placeholder tokens"
            )
        return h.masked_scatter(mask.unsqueeze(-1), features.to(h.dtype))

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: Any = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_position_ids: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_position_ids: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Inputs are named and shaped as the HF processor emits them; ``tokens`` is one
        packed sequence (``positions`` restart at 0 per document)."""
        tokens_T = self._flatten_tokens(tokens)
        if positions is None:
            positions = torch.arange(tokens_T.shape[0], device=tokens_T.device)
        positions = positions.reshape(-1)
        image = tokens_T == self.image_token_id
        video = tokens_T == self.video_token_id
        audio = tokens_T == self.audio_token_id
        text_tokens = tokens_T.masked_fill(image | video | audio, PAD_TOKEN_ID)
        h = self._embed_tokens(text_tokens)
        for name, mask, pixels, ids in (
            ("image", image, pixel_values, image_position_ids),
            ("video", video, pixel_values_videos, video_position_ids),
        ):
            if pixels is not None:
                h = self._scatter(h, mask, self._vision_features(pixels, ids), name)
            elif mask.any():
                raise ValueError(f"{name} placeholders without {name} pixels")
        if input_features is not None:
            features = self._audio_features(input_features, input_features_mask)
            h = self._scatter(h, audio, features, "audio")
        elif audio.any():
            raise ValueError("audio placeholders without input_features")

        # As HF: the per-layer token lookup sees pad ids, the projection the merged embeddings.
        per_layer_inputs = None if self.ple is None else self.ple(text_tokens, h)

        if attention_metadata is None:
            documents = torch.cumsum((positions == 0).int(), dim=0)
            blocks = image_block_ids(image | video, documents)
            attention_metadata = {
                Gemma4MultimodalSDPAInnerAttention: torch.stack(
                    [documents, blocks.to(documents.dtype)]
                )
            }
        return self._decode(
            h,
            per_layer_inputs,
            positions,
            attention_metadata,
            padding_mask=padding_mask,
            batched=tokens.dim() == 2,
        )


def _encoders(hf: dict[str, Any]) -> dict[str, Any]:
    """Encoder settings from the checkpoint's config.json."""
    vision, audio = hf["vision_config"], hf.get("audio_config")
    if "mm_embed_dim" in vision:  # gemma4_unified: no encoder towers
        return dict(
            vision_encoder=Gemma4VisionEmbedder.Config(
                dim=vision["mm_embed_dim"],
                patch_dim=vision["model_patch_size"] ** 2 * 3,
                position_embedding_size=vision["mm_posemb_size"],
            ),
            vision_dim=vision["output_proj_dims"],
            audio_dim=audio["output_proj_dims"],
            unified=True,
            image_attention=ALL_BIDIRECTIONAL,
        )
    out = dict(
        vision_encoder=Gemma4VisionEncoder.Config(
            dim=vision["hidden_size"],
            hidden_dim=vision["intermediate_size"],
            n_layers=vision["num_hidden_layers"],
            n_heads=vision["num_attention_heads"],
            head_dim=vision["head_dim"],
            use_clipped_linears=vision["use_clipped_linears"],
            standardize=vision["standardize"],
            patch_size=vision["patch_size"],
            position_embedding_size=vision["position_embedding_size"],
            pooling_kernel_size=vision["pooling_kernel_size"],
            rope_theta=vision["rope_parameters"]["rope_theta"],
            norm_eps=vision["rms_norm_eps"],
        ),
        vision_dim=vision["hidden_size"],
        # The edge models (with audio) attend causally over images.
        image_attention=CAUSAL if audio else SLIDING_BIDIRECTIONAL,
    )
    if audio:
        out["audio_encoder"] = Gemma4AudioEncoder.Config(
            dim=audio["hidden_size"],
            out_dim=audio["output_proj_dims"],
            n_layers=audio["num_hidden_layers"],
            n_heads=audio["num_attention_heads"],
            conv_channels=tuple(audio["subsampling_conv_channels"]),
            conv_kernel_size=audio["conv_kernel_size"],
            chunk_size=audio["attention_chunk_size"],
            context_left=audio["attention_context_left"],
            logit_cap=audio["attention_logit_cap"],
            use_clipped_linears=audio["use_clipped_linears"],
            norm_eps=audio["rms_norm_eps"],
        )
        out["audio_dim"] = audio["output_proj_dims"]
    return out


def build_multimodal_config(
    flavor: str,
    *,
    seq_len: int | None = None,
    parallelism: ParallelismConfig | None = None,
    text_config: Gemma4Model.Config | None = None,
    encoders: dict[str, Any] | None = None,
    hf_assets_path: str | None = None,
) -> Gemma4MultimodalModel.Config:
    """The text flavor plus its encoders. ``text_config``/``encoders`` override for tests."""
    parallelism = parallelism or ParallelismConfig()
    if parallelism.tensor_parallel_degree > 1:  # SP is inert without TP
        raise ValueError("Gemma 4 multimodal does not support TP yet")
    text = text_config or build_model_config(
        flavor,
        parallelism=parallelism,
        seq_len=seq_len,
        attn_backend="sdpa",
        hf_assets_path=hf_assets_path,
    )
    mm = encoders or _encoders(load_hf_config(flavor, hf_assets_path))
    mode = mm["image_attention"]
    for layer in text.layers:
        inner = layer.attention.inner_attention
        sliding = layer.attention.layer_type != GLOBAL
        layer.attention.inner_attention = Gemma4MultimodalSDPAInnerAttention.Config(
            sliding_window_size=inner.sliding_window_size,
            sharding_config=inner.sharding_config,
            bidirectional_blocks=mode == ALL_BIDIRECTIONAL
            or (mode == SLIDING_BIDIRECTIONAL and sliding),
        )
    fields = {f: getattr(text, f) for f in text.__dataclass_fields__ if f != "_owner"}
    return Gemma4MultimodalModel.Config(**fields, **mm)
