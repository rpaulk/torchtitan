# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron-Labs-Sigma: continuous (Gaussian) block diffusion over 16-D token embeddings.

The backbone and the two-stream attention mask are Nemotron-Labs-Diffusion's. The
released repository ships only the sampler, so the training objective follows the
report (arXiv 2610.02665), eqs. (2)-(5) and its SFT setup (App. G.1):

    L = prior + R / p_rec * reconstruction + (1 - R) / (1 - p_rec) * diffusion

per token, with one ``t`` and one Bernoulli ``R`` per block. As in that SFT setup,
the embedding matrix, the noise schedule and its endpoints are frozen. The
report's next-token term is not included: it reads a second head that the
released base checkpoint does not ship.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from torchtitan.components.loss import Loss, LossResult
from torchtitan.distributed.spmd_types import annotate_input_spmd_types
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder_sharding import decoder_input_sharding
from torchtitan.models.nemotron_labs_diffusion.model import (
    dual_stream_mask,
    DualStreamFlexInnerAttention,
    NemotronLabsDiffusionModel,
)

from .state_dict_adapter import NemotronLabsSigmaStateDictAdapter


def bernstein(t: torch.Tensor, control_points: torch.Tensor) -> torch.Tensor:
    """De Casteljau evaluation of a Bezier curve on ``t`` of shape ``[N]``."""
    t = t.double().reshape(-1, 1)
    values = control_points.double().expand(t.shape[0], -1)
    for width in range(control_points.numel() - 1, 0, -1):
        values = (1.0 - t) * values[:, :width] + t * values[:, 1 : width + 1]
    return values[:, 0]


def gamma_features(gamma: torch.Tensor) -> torch.Tensor:
    """64 sinusoidal features of the noise level ``gamma`` (``[T]`` -> ``[T, 64]``)."""
    frequencies = torch.linspace(-5.0, 5.0, 32, device=gamma.device).exp()
    angles = frequencies * gamma.unsqueeze(-1)
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class SigmaDiffusionWeights(Module):
    """The diffusion-only weights. Names follow no HF module; see the adapter."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        vocab_size: int
        dim: int
        embed_dim: int
        schedule_degree: int
        self_condition: bool

    def __init__(self, config: Config):
        super().__init__()

        def parameter(*shape):
            return torch.nn.Parameter(torch.empty(*shape, dtype=torch.float32))

        self.embedding = parameter(config.vocab_size, config.embed_dim)
        self.input_proj = parameter(config.dim, config.embed_dim)
        if config.self_condition:
            self.selfcond_proj = parameter(config.dim, config.embed_dim)
        self.gamma_proj = parameter(config.dim, 64)
        self.increments = parameter(config.schedule_degree)
        self.endpoints = parameter(2)
        # Frozen, as in the report's SFT: their own optimizers (Riemannian Adam,
        # projected schedule updates) are not implemented.
        for frozen in (self.embedding, self.increments, self.endpoints):
            frozen.requires_grad_(False)

    def forward(self):
        raise NotImplementedError("Read the parameters from the model's forward.")


class NemotronLabsSigmaModel(NemotronLabsDiffusionModel):
    state_dict_adapter_cls = NemotronLabsSigmaStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(NemotronLabsDiffusionModel.Config):
        diffusion: SigmaDiffusionWeights.Config
        recon_probability: float = 0.1
        time_conditioning: bool = True
        output_prior: bool = True
        logit_chunks: int = 8

    def __init__(self, config: Config):
        super().__init__(config)
        self.diffusion = config.diffusion.build()

    def embedding_matrix(self) -> torch.Tensor:
        """``[V, embed_dim]`` in fp32, rows on the unit sphere."""
        matrix = self.diffusion.embedding.float()
        return matrix / (torch.linalg.norm(matrix, dim=1, keepdim=True) + 1e-8)

    def schedule(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``gamma(t)`` and ``d gamma / dt`` in fp64."""
        increments = self.diffusion.increments.double()
        points = torch.cat([increments.new_zeros(1), increments.cumsum(0)])
        gamma_0, gamma_1 = self.diffusion.endpoints.double().unbind()
        span = gamma_1 - gamma_0
        slope = increments.numel() * bernstein(t, increments)
        return gamma_0 + span * bernstein(t, points), span * slope

    def _run_layers(self, h, positions, attention_metadata):
        metadata = attention_metadata[DualStreamFlexInnerAttention]
        for layer in self.layers.values():
            h = layer(h, metadata, positions)
        return self.norm(h)

    def _logits(self, hidden, prior_latent, matrix):
        """Diffusion-head logits plus the output prior, in fp32."""
        logits = self.lm_head(hidden).float()
        if self.config.output_prior:
            logits = logits + prior_latent @ matrix.t()
        return logits

    def denoise(
        self,
        clean_tokens: torch.Tensor,
        z: torch.Tensor,
        gamma: torch.Tensor,
        positions: torch.Tensor,
        attention_metadata,
        self_condition: torch.Tensor | None = None,
    ):
        """One denoiser evaluation on ``[noisy || clean]``.

        ``z`` (``[T, embed_dim]``) and ``gamma`` (``[T]``) describe the noisy
        stream. Returns the noisy stream's hidden states, the latent term of the
        output prior and the embedding matrix.
        """
        matrix = self.embedding_matrix()
        embed_dim = z.shape[-1]
        gamma = gamma.double()
        alpha_sq, sigma_sq = torch.sigmoid(-gamma), torch.sigmoid(gamma)
        variance = (alpha_sq / embed_dim + sigma_sq).float()
        x_in = (z.float() / variance.sqrt().unsqueeze(-1)).float()
        h = F.linear(x_in, self.diffusion.input_proj.float())
        if self_condition is not None:
            h = h + F.linear(
                self_condition.float() * math.sqrt(embed_dim),
                self.diffusion.selfcond_proj.float(),
            )
        if self.config.time_conditioning:
            h = h + F.linear(
                gamma_features(gamma.float()), self.diffusion.gamma_proj.float()
            )
        clean = self.tok_embeddings(clean_tokens)
        h = torch.cat([h.to(clean.dtype), clean])
        hidden = self._run_layers(h, positions, attention_metadata)[: z.shape[0]]
        prior_latent = (alpha_sq.sqrt() / sigma_sq).float().unsqueeze(-1) * z.float()
        return hidden, prior_latent, matrix

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata=None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
        block_time: torch.Tensor,
        reconstruct: torch.Tensor,
        noise: torch.Tensor,
        supervised: torch.Tensor,
        self_condition: bool = False,
    ) -> torch.Tensor:
        """Per-token loss ``[T]`` for the noisy half of ``tokens`` (``[2T]``).

        Args:
            block_time: ``[T]`` uniform draws, equal within a block.
            reconstruct: ``[T]`` bool, the block takes the reconstruction term
                (at ``t = 0``) instead of the diffusion term.
            noise: ``[T, embed_dim]`` standard normal draws.
            supervised: ``[T]`` bool. Other tokens stay at their clean embedding
                and carry no loss.
            self_condition: first predict without gradients and feed that back.
        """
        del padding_mask, aux_loss_denominators
        half = tokens.shape[0] // 2
        targets, clean_tokens = tokens[:half], tokens[half:]
        matrix = self.embedding_matrix()
        embed_dim = matrix.shape[1]
        e = matrix[targets]
        gamma, gamma_slope = self.schedule(torch.where(reconstruct, 0.0, block_time))
        alpha_sq, sigma_sq = torch.sigmoid(-gamma), torch.sigmoid(gamma)
        z = alpha_sq.sqrt().unsqueeze(-1) * e + sigma_sq.sqrt().unsqueeze(-1) * noise
        z = torch.where(supervised.unsqueeze(-1), z, e.double()).float()

        x_sc = None
        if self_condition:
            with torch.no_grad():
                hidden, prior_latent, _ = self.denoise(
                    clean_tokens, z, gamma, positions, attention_metadata
                )
                x_sc = torch.cat(
                    [
                        F.softmax(self._logits(h, p, matrix), -1) @ matrix
                        for h, p in zip(
                            hidden.chunk(self.config.logit_chunks),
                            prior_latent.chunk(self.config.logit_chunks),
                            strict=True,
                        )
                    ]
                )
        hidden, prior_latent, _ = self.denoise(
            clean_tokens, z, gamma, positions, attention_metadata, x_sc
        )

        def data_terms(h, p, target, clean_e):
            logits = self._logits(h, p, matrix)
            log_probs = F.log_softmax(logits, -1)
            cross_entropy = -log_probs.gather(-1, target[:, None])[:, 0]
            mean = log_probs.exp() @ matrix
            return cross_entropy, (mean - clean_e).square().sum(-1)

        chunks = self.config.logit_chunks
        parts = []
        for chunk in zip(
            hidden.chunk(chunks),
            prior_latent.chunk(chunks),
            targets.chunk(chunks),
            e.chunk(chunks),
            strict=True,
        ):
            if torch.is_grad_enabled():
                parts.append(checkpoint(data_terms, *chunk, use_reentrant=False))
            else:
                parts.append(data_terms(*chunk))
        cross_entropy = torch.cat([part[0] for part in parts]).double()
        squared_error = torch.cat([part[1] for part in parts]).double()

        # -1/2 SNR'(t) ||e_theta - e||^2 with SNR = exp(-gamma).
        diffusion_term = 0.5 * torch.exp(-gamma) * gamma_slope * squared_error
        gamma_1 = self.diffusion.endpoints[1].double()
        sigma_sq_1 = torch.sigmoid(gamma_1)
        prior = 0.5 * (
            torch.sigmoid(-gamma_1)
            + embed_dim * (sigma_sq_1 - 1.0 - torch.log(sigma_sq_1))
        )
        p_rec = self.config.recon_probability
        data = torch.where(
            reconstruct, cross_entropy / p_rec, diffusion_term / (1.0 - p_rec)
        )
        return torch.where(supervised, prior + data, 0.0)

    def preprocess_inputs(
        self, input_dict, *, parallelism_context, parallelism, **kwargs
    ):
        if (
            parallelism_context.cp_enabled
            or parallelism_context.pp_enabled
            or parallelism_context.tp_enabled
        ):
            raise NotImplementedError("Nemotron-Labs-Sigma supports FSDP only.")
        labels = input_dict.pop("labels")
        inputs = input_dict.pop("input")
        blocks = input_dict.pop("blocks")
        input_dict["attention_metadata"] = {
            DualStreamFlexInnerAttention: dual_stream_mask(
                input_dict["positions"],
                blocks,
                block_size=self.config.layers[0].attention.inner_attention.block_size,
            )
        }
        sharding = decoder_input_sharding()
        typed = annotate_input_spmd_types(
            parallelism_context,
            {"input": inputs, "labels": labels, "positions": input_dict["positions"]},
            sharding,
        )
        input_dict["positions"] = typed["positions"]
        return typed["input"], typed["labels"], input_dict, {}


class SummedTokenLoss(Loss[torch.Tensor]):
    """``sum(per_token_loss) / global_loss_token_counts``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        pass

    def __init__(self, config: Config):
        del config

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        global_loss_token_counts: torch.Tensor | None = None,
        **kwargs,
    ) -> LossResult:
        del labels, kwargs
        loss = pred.sum()
        if global_loss_token_counts is not None:
            loss = loss / global_loss_token_counts
        return loss.float(), {}


__all__ = [
    "NemotronLabsSigmaModel",
    "SigmaDiffusionWeights",
    "SummedTokenLoss",
    "bernstein",
    "gamma_features",
]
