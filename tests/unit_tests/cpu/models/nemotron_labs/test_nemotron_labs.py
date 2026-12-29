# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron-Labs-Diffusion and Sigma: tiny random reference models vs ours.

The parity tests run the modeling code that ships with the checkpoints. Set
``NEMOTRON_LABS_DIFFUSION_HF_PATH`` and ``NEMOTRON_LABS_SIGMA_HF_PATH`` to the
downloaded model directories to run them.
"""

import json
import os
import sys
import unittest
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from torchtitan.components.data.dataset import TextSequence
from torchtitan.components.data.types import (
    DatasetBuildContext,
    TokenizedTrainingMicrobatch,
)
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.nemotron_labs_diffusion import make_model_config
from torchtitan.models.nemotron_labs_diffusion.data import (
    DiffusionCollator,
    make_two_stream_batch,
)
from torchtitan.models.nemotron_labs_diffusion.loss import TwoStreamCrossEntropyLoss
from torchtitan.models.nemotron_labs_diffusion.model import dual_stream_mask
from torchtitan.models.nemotron_labs_sigma import (
    make_model_config as make_sigma_config,
)
from torchtitan.models.nemotron_labs_sigma.data import make_sigma_batch, SigmaCollator
from torchtitan.models.nemotron_labs_sigma.model import bernstein, gamma_features

SEQ, VOCAB, BLOCK, DIM = 24, 128, 4, 64
DIFFUSION_PATH = os.environ.get("NEMOTRON_LABS_DIFFUSION_HF_PATH")
SIGMA_PATH = os.environ.get("NEMOTRON_LABS_SIGMA_HF_PATH")


def _hf_config(**overrides):
    """A tiny version of the released config.json."""
    rope = {
        "rope_type": "yarn",
        "rope_theta": 1000000.0,
        "factor": 16.0,
        "original_max_position_embeddings": 16384,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "llama_4_scaling_beta": 0.1,
    }
    config = dict(
        vocab_size=VOCAB,
        hidden_size=DIM,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hidden_act="silu",
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        rope_parameters=rope,
        initializer_range=0.02,
        attention_bias=False,
        mlp_bias=False,
        sliding_window=None,
        tie_word_embeddings=False,
        mask_token_id=1,
        block_size=BLOCK,
        dlm_paradigm="block_diff",
    )
    config.update(overrides)
    return config


def _sigma_hf_config(**overrides):
    config = _hf_config(
        embed_dim=16,
        replaid_selfcond=True,
        replaid_clean_ar_embedding=True,
        replaid_disable_output_prior=False,
        replaid_disable_time_conditioning=False,
        schedule_parameterization="projected_bernstein",
        schedule_degree=8,
    )
    config.update(overrides)
    return config


def _reference_class(path, module, name):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    return get_class_from_dynamic_module(f"{module}.{name}", path)


def _randomize(model):
    # Ones-initialized norms would hide a permutation mistake.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
            elif p.dim() == 2:
                p.normal_(std=0.1)


def _load(cfg, reference):
    model = cfg.build()
    model.init_states()
    adapter = model.state_dict_adapter_cls(cfg, None)
    converted = adapter.from_hf(dict(reference.state_dict()))
    missing, unexpected = model.load_state_dict(converted, strict=False)
    names = dict(model.named_parameters())
    assert not unexpected, unexpected
    assert not [n for n in missing if n in names], missing
    return model, adapter


def _positions(*lengths):
    return torch.cat([torch.arange(n) for n in lengths])


class TestDualStreamMask(unittest.TestCase):
    def test_mask_pattern(self):
        clean = _positions(5, 3)
        positions = torch.cat([clean, clean])
        mask = dual_stream_mask(positions, positions // 2, block_size=1).to_dense()
        mask = mask[0, 0] if mask.dim() == 4 else mask
        document = [0] * 5 + [1] * 3
        block = (clean // 2).tolist()
        half = 8
        for q in range(2 * half):
            for k in range(2 * half):
                i, j = q % half, k % half
                same_doc = document[i] == document[j]
                if q < half and k < half:
                    expected = block[i] == block[j]
                elif q < half:
                    expected = block[i] > block[j]
                elif k >= half:
                    expected = i >= j
                else:
                    expected = False
                self.assertEqual(bool(mask[q, k]), same_doc and expected, (q, k))


def _text_batch():
    # Two documents (5 and 4 tokens) and 3 padding tokens; the second has a prompt.
    tokens = torch.tensor([2, 10, 11, 12, 13, 2, 20, 21, 22, 0, 0, 0])
    labels = torch.tensor([10, 11, 12, 13, 14, -100, -100, 22, 23, -100, -100, -100])
    positions = _positions(5, 4, 3)
    padding = torch.tensor([False] * 9 + [True] * 3)
    return TokenizedTrainingMicrobatch(
        input=tokens,
        labels=labels,
        positions=positions,
        padding_mask=padding,
        loss_token_counts=torch.tensor(7),
        routing_token_counts=torch.zeros(0, dtype=torch.int64),
    )


class TestCollators(unittest.TestCase):
    def test_two_stream_batch(self):
        batch = _text_batch()
        config = DiffusionCollator.Config(mask_token_id=1, diffusion_weight=0.5)
        out = make_two_stream_batch(batch, config, np.random.default_rng(0))
        half = batch.input.shape[0]
        noisy, labels = out.input[:half], out.labels[:half]
        masked = labels != IGNORE_INDEX
        self.assertTrue(masked.any())
        self.assertTrue((noisy[masked] == 1).all())
        # Only supervised tokens are masked, and labels hold the original token.
        self.assertTrue((batch.labels[masked] != IGNORE_INDEX).all())
        torch.testing.assert_close(labels[masked], batch.labels[masked])
        supervised = batch.labels != IGNORE_INDEX
        torch.testing.assert_close(
            noisy[supervised & ~masked], batch.labels[supervised & ~masked]
        )
        # A prompt position holds the next token of its document.
        self.assertEqual(noisy[5].item(), 20)
        torch.testing.assert_close(out.input[half:], batch.input)
        torch.testing.assert_close(out.labels[half:], batch.labels)
        torch.testing.assert_close(out.positions[:half], batch.positions + 1)
        weights = out.model_kwargs["loss_kwargs"]["token_weights"]
        # One p per document, weights diffusion_weight / p.
        first = weights[:5][masked[:5]]
        self.assertTrue(torch.allclose(first, first[:1]))
        self.assertTrue((first >= 0.5 - 1e-6).all())
        self.assertEqual(
            out.loss_token_counts.item(), masked.sum().item() + supervised.sum().item()
        )

    def test_sigma_batch(self):
        batch = _text_batch()
        config = SigmaCollator.Config(block_size=2, embed_dim=16)
        out = make_sigma_batch(batch, config, np.random.default_rng(0))
        blocks = out.model_kwargs["blocks"]
        noisy, clean = blocks[:12], blocks[12:]
        # Full supervision: position // block_size.
        self.assertEqual(noisy[:5].tolist(), [0, 1, 1, 2, 2])
        self.assertEqual(clean[:5].tolist(), [0, 0, 1, 1, 2])
        # With a prompt the grid starts at the first supervised token (position 3).
        self.assertEqual(noisy[5:9].tolist(), [-1, -1, 0, 0])
        self.assertEqual(clean[5:9].tolist(), [-2, -1, -1, 0])
        t = out.model_kwargs["block_time"]
        self.assertEqual(t[1].item(), t[2].item())
        self.assertNotEqual(t[0].item(), t[1].item())
        self.assertEqual(out.loss_token_counts.item(), 7)

    def test_sigma_self_condition_is_the_same_on_every_rank(self):
        context = DatasetBuildContext(
            tokenizer=None,
            max_context_length=8,
            num_tokens_per_microbatch=8,
            read_options=None,
        )
        config = SigmaCollator.Config(block_size=2)
        ranks = [SigmaCollator(config, context=context) for _ in range(2)]
        flags = []
        for step in range(32):
            # Ranks see different data.
            per_rank = []
            for rank, collator in enumerate(ranks):
                ids = np.arange(8) + 100 * rank + step
                out = collator([TextSequence(input_ids=ids, labels=ids + 1)])
                per_rank.append(out.model_kwargs["self_condition"])
            self.assertEqual(per_rank[0], per_rank[1])
            flags.append(per_rank[0])
        self.assertTrue(any(flags) and not all(flags))


class TestSchedule(unittest.TestCase):
    def test_bernstein_linear_and_derivative(self):
        increments = torch.full((8,), 1 / 8, dtype=torch.float64)
        points = torch.cat([torch.zeros(1, dtype=torch.float64), increments.cumsum(0)])
        t = torch.linspace(0, 1, 7, dtype=torch.float64)
        torch.testing.assert_close(bernstein(t, points), t)
        increments = torch.rand(8, dtype=torch.float64)
        increments /= increments.sum()
        points = torch.cat([torch.zeros(1, dtype=torch.float64), increments.cumsum(0)])
        t.requires_grad_(True)
        (grad,) = torch.autograd.grad(bernstein(t, points).sum(), t)
        torch.testing.assert_close(8 * bernstein(t, increments), grad)


@unittest.skipUnless(DIFFUSION_PATH, "NEMOTRON_LABS_DIFFUSION_HF_PATH is not set")
class TestDiffusionParity(unittest.TestCase):
    def _pair(self, paradigm, objective, **hf_overrides):
        torch.manual_seed(0)
        hf = _hf_config(dlm_paradigm=paradigm, **hf_overrides)
        module = "modeling_nemotron_labs_diffusion"
        cls = _reference_class(DIFFUSION_PATH, module, "NemotronLabsDiffusionModel")
        config_cls = _reference_class(
            DIFFUSION_PATH,
            "configuration_nemotron_labs_diffusion",
            "NemotronLabsDiffusionConfig",
        )
        reference = cls(config_cls(**json.loads(json.dumps(hf))))
        # The reference compiles its flex kernel with autotuning and builds its
        # mask on CUDA; run both on CPU.
        module_globals = sys.modules[cls.__module__]
        module_globals.fused_flex_attention = flex_attention
        module_globals.create_block_mask = partial(create_block_mask, device="cpu")
        _randomize(reference)
        cfg = make_model_config(
            "flex",
            objective=objective,
            seq_len=SEQ,
            parallelism=ParallelismConfig(),
            hf=hf,
        )
        model, adapter = _load(cfg, reference)
        return reference, model, adapter

    def _metadata(self, model, positions):
        return model._get_attention_metadata(positions)

    def test_causal_logits_and_round_trip(self):
        # original_max_position_embeddings=8 exercises the long-context scaling.
        for original in (16384, 8):
            with self.subTest(original=original):
                rope = _hf_config()["rope_parameters"]
                rope["original_max_position_embeddings"] = original
                reference, model, adapter = self._pair(
                    "autoregressive", "ar", rope_parameters=rope
                )
                ids = torch.randint(2, VOCAB, (1, SEQ))
                positions = torch.arange(SEQ)
                with torch.no_grad():
                    out = reference.encoder(input_ids=ids, use_causal_mask=True)
                    expected = reference.diffusion_head(out.last_hidden_state)[0]
                    actual = model(ids[0], positions, self._metadata(model, positions))
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
                back = adapter.to_hf(dict(model.state_dict()))
                for name, value in reference.state_dict().items():
                    torch.testing.assert_close(back[name], value, rtol=0, atol=0)

    def test_two_stream_logits_and_loss(self):
        reference, model, _ = self._pair("block_diff", "diffusion")
        reference.train()
        ids = torch.randint(2, VOCAB, (1, SEQ))
        masked = torch.rand(1, SEQ) < 0.5
        p_mask = torch.full((1, SEQ), 0.5)
        noisy = torch.where(masked, 1, ids)
        positions = torch.arange(SEQ).repeat(2)
        with torch.no_grad():
            expected = reference(
                ids, labels=ids, masked_indices=masked.clone(), p_mask=p_mask
            )
            actual = model(
                torch.cat([noisy[0], ids[0]]),
                positions,
                self._metadata(model, positions),
            )
        torch.testing.assert_close(
            actual[:SEQ], expected.logits[0], rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            actual[SEQ:-1], expected.causal_logits, rtol=1e-4, atol=1e-4
        )

        # The last clean token has no next token in the reference's loss.
        next_tokens = torch.cat([ids[0, 1:], torch.tensor([IGNORE_INDEX])])
        labels = torch.cat([torch.where(masked[0], ids[0], IGNORE_INDEX), next_tokens])
        weights = torch.cat([masked[0] / 0.5, torch.ones(SEQ)])
        loss, _ = TwoStreamCrossEntropyLoss.Config().build()(
            actual,
            labels,
            token_weights=weights,
            is_diffusion=torch.arange(2 * SEQ) < SEQ,
        )
        total, count = expected.loss
        torch.testing.assert_close(loss, total.float(), rtol=1e-5, atol=1e-4)
        self.assertEqual(count.item(), masked.sum().item() + SEQ)

    def test_bidirectional_block(self):
        reference, model, _ = self._pair(
            "bidirectional", "diffusion", block_size=SEQ + 1
        )
        ids = torch.randint(2, VOCAB, (1, SEQ))
        positions = torch.arange(SEQ).repeat(2)
        with torch.no_grad():
            expected = reference.diffusion_head(
                reference.encoder(input_ids=ids).last_hidden_state
            )[0]
            actual = model(
                torch.cat([ids[0], ids[0]]),
                positions,
                self._metadata(model, positions),
            )[:SEQ]
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    @unittest.skipUnless(torch.cuda.is_available(), "flex backward needs a GPU")
    def test_backward(self):
        _, model, _ = self._pair("block_diff", "diffusion")
        model.cuda()
        ids = torch.randint(2, VOCAB, (SEQ,), device="cuda")
        positions = torch.arange(SEQ, device="cuda").repeat(2)
        logits = model(
            torch.cat([ids, ids]), positions, self._metadata(model, positions)
        )
        F.cross_entropy(logits, torch.cat([ids, ids])).backward()
        self.assertTrue(
            all(
                p.grad is not None and p.grad.isfinite().all()
                for p in model.parameters()
            )
        )


@unittest.skipUnless(SIGMA_PATH, "NEMOTRON_LABS_SIGMA_HF_PATH is not set")
class TestSigmaParity(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        hf = _sigma_hf_config()
        cls = _reference_class(
            SIGMA_PATH, "modeling_nemotron_labs_sigma", "NemotronLabsSigmaModel"
        )
        config_cls = _reference_class(
            SIGMA_PATH,
            "configuration_nemotron_labs_sigma",
            "NemotronLabsSigmaConfig",
        )
        self.reference = cls(config_cls(**json.loads(json.dumps(hf)))).eval()
        _randomize(self.reference)
        with torch.no_grad():
            self.reference.noise_schedule.increment_values.copy_(
                torch.softmax(torch.randn(8), 0)
            )
            self.reference.gamma_bounds.endpoint_values.copy_(torch.tensor([-3.0, 6.0]))
        cfg = make_sigma_config(seq_len=SEQ, parallelism=ParallelismConfig(), hf=hf)
        self.model, self.adapter = _load(cfg, self.reference)
        self.tokens = torch.randint(2, VOCAB, (SEQ + 1,))
        # Row i of the noisy half holds token i + 1 at position i + 1.
        self.positions = torch.cat([torch.arange(SEQ) + 1, torch.arange(SEQ)])
        self.metadata = {
            type(self.model.layers["0"].attention.inner_attention): dual_stream_mask(
                self.positions, self.positions // BLOCK, block_size=128
            )
        }

    def test_round_trip(self):
        back = self.adapter.to_hf(dict(self.model.state_dict()))
        for name, value in self.reference.state_dict().items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)

    def test_schedule_and_time_features(self):
        t = torch.linspace(0, 1, 5)
        gamma, _ = self.model.schedule(t)
        g0, g1 = self.reference.gamma_bounds()
        expected = g0 + (g1 - g0) * self.reference.noise_schedule(t)
        torch.testing.assert_close(gamma, expected)
        reference_module = sys.modules[type(self.reference).__module__]
        torch.testing.assert_close(
            gamma_features(gamma.float()),
            reference_module._gamma_embed(gamma.float()),
        )

    def _reference_block_logits(self, z, gamma, block, self_condition):
        reference = self.reference
        start = block * BLOCK
        cache = sys.modules[type(reference).__module__].KVCache(
            reference.config.num_hidden_layers
        )
        key_valid = torch.ones(1, start, dtype=torch.bool)
        reference._encode_clean(
            self.tokens[None, :start], 0, torch.arange(start)[None], key_valid, cache
        )
        logits, _, _, _ = reference._denoise_block(
            z[None],
            gamma,
            cache,
            key_valid,
            torch.arange(start, start + BLOCK)[None],
            reference.replaid_embedding_matrix().float(),
            None if self_condition is None else self_condition[None],
            1.0,
        )
        return logits[0]

    def test_denoiser_logits(self):
        z = torch.randn(SEQ, 16)
        x_sc = torch.randn(SEQ, 16)
        for block in (1, 3):
            # Rows of the noisy half that hold the block's positions.
            rows = slice(block * BLOCK - 1, (block + 1) * BLOCK - 1)
            gamma = torch.full((1,), 0.7 * block, dtype=torch.float64)
            for self_condition in (None, x_sc):
                with self.subTest(block=block, sc=self_condition is not None):
                    with torch.no_grad():
                        hidden, prior, matrix = self.model.denoise(
                            self.tokens[:SEQ],
                            z,
                            gamma.expand(SEQ),
                            self.positions,
                            self.metadata,
                            self_condition,
                        )
                        actual = self.model._logits(hidden, prior, matrix)[rows]
                        expected = self._reference_block_logits(
                            z[rows],
                            gamma,
                            block,
                            None if self_condition is None else x_sc[rows],
                        )
                    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    def test_loss_terms(self):
        model = self.model
        targets = self.tokens[1:]
        noise = torch.randn(SEQ, 16)
        t = torch.full((SEQ,), 0.3)
        reconstruct = torch.arange(SEQ) < SEQ // 2
        supervised = torch.arange(SEQ) != 2
        with torch.no_grad():
            loss = model(
                torch.cat([targets, self.tokens[:SEQ]]),
                self.positions,
                self.metadata,
                block_time=t,
                reconstruct=reconstruct,
                noise=noise,
                supervised=supervised,
            )
        # The same terms from eqs. (2) and (5), written out.
        matrix = model.embedding_matrix()
        e = matrix[targets]
        gamma, slope = model.schedule(torch.where(reconstruct, 0.0, t))
        alpha_sq, sigma_sq = torch.sigmoid(-gamma), torch.sigmoid(gamma)
        z = alpha_sq.sqrt()[:, None] * e + sigma_sq.sqrt()[:, None] * noise
        z = torch.where(supervised[:, None], z, e.double()).float()
        with torch.no_grad():
            hidden, prior_latent, _ = model.denoise(
                self.tokens[:SEQ], z, gamma, self.positions, self.metadata
            )
            logits = model._logits(hidden, prior_latent, matrix)
        cross_entropy = F.cross_entropy(logits, targets, reduction="none")
        error = (logits.softmax(-1) @ matrix - e).square().sum(-1)
        snr_slope = -torch.exp(-gamma) * slope
        a1 = torch.sigmoid(-torch.tensor(6.0, dtype=torch.float64))
        s1 = 1 - a1
        kl = torch.distributions.kl_divergence(
            torch.distributions.Normal(a1.sqrt() * e.double(), s1.sqrt()),
            torch.distributions.Normal(0.0, 1.0),
        ).sum(-1)
        data = torch.where(
            reconstruct, cross_entropy / 0.1, -0.5 * snr_slope * error / 0.9
        )
        torch.testing.assert_close(
            loss, torch.where(supervised, kl + data, 0.0), rtol=1e-4, atol=1e-4
        )
        self.assertEqual(loss[2].item(), 0.0)
        self.assertTrue((slope > 0).all())

    def test_self_conditioned_pass_uses_first_prediction(self):
        kwargs = dict(
            block_time=torch.full((SEQ,), 0.5),
            reconstruct=torch.zeros(SEQ, dtype=torch.bool),
            noise=torch.randn(SEQ, 16),
            supervised=torch.ones(SEQ, dtype=torch.bool),
        )
        tokens = torch.cat([self.tokens[1:], self.tokens[:SEQ]])
        with torch.no_grad():
            plain = self.model(tokens, self.positions, self.metadata, **kwargs)
            conditioned = self.model(
                tokens, self.positions, self.metadata, self_condition=True, **kwargs
            )
        self.assertFalse(torch.allclose(plain, conditioned))

    @unittest.skipUnless(torch.cuda.is_available(), "flex backward needs a GPU")
    def test_gradients_and_frozen_parameters(self):
        model = self.model.cuda()
        positions = self.positions.cuda()
        metadata = {
            key: dual_stream_mask(positions, positions // BLOCK, block_size=128)
            for key in self.metadata
        }
        reconstruct = torch.arange(SEQ, device="cuda") < SEQ // 2
        loss = model(
            torch.cat([self.tokens[1:], self.tokens[:SEQ]]).cuda(),
            positions,
            metadata,
            block_time=torch.full((SEQ,), 0.3, device="cuda"),
            reconstruct=reconstruct,
            noise=torch.randn(SEQ, 16, device="cuda"),
            supervised=torch.ones(SEQ, dtype=torch.bool, device="cuda"),
            self_condition=True,
        )
        loss.sum().backward()
        frozen = ("diffusion.embedding", "diffusion.increments", "diffusion.endpoints")
        for name, p in model.named_parameters():
            if name in frozen:
                self.assertIsNone(p.grad, name)
            else:
                self.assertTrue(p.grad is not None and p.grad.isfinite().all(), name)


if __name__ == "__main__":
    unittest.main()
