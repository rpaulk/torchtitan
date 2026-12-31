# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Jamba: tiny random HF model vs ours, and the adapter round trip."""

import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.jamba import build_model_config, JambaModel
from torchtitan.models.jamba.flavors import make_model_config
from torchtitan.models.jamba.mamba import selective_scan
from transformers import JambaConfig, JambaForCausalLM

_SEQ = 40
_VOCAB = 128
_RTOL, _ATOL = 1e-4, 1e-5


def _hf_config(num_experts: int = 1) -> JambaConfig:
    return JambaConfig(
        vocab_size=_VOCAB,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        attn_layer_period=2,
        attn_layer_offset=1,
        num_experts=num_experts,
        num_experts_per_tok=min(num_experts, 2),
        mamba_d_state=8,
        mamba_dt_rank=4,
        mamba_d_conv=4,
        mamba_expand=2,
        max_position_embeddings=_SEQ,
        pad_token_id=0,
        tie_word_embeddings=True,
        attn_implementation="sdpa",
        dtype=torch.float32,
    )


def _models(attn_backend, num_experts: int = 1):
    torch.manual_seed(0)
    config = _hf_config(num_experts)
    hf = JambaForCausalLM(config).float().eval()
    # Constant initial values would hide a mixed-up mapping.
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name or name.endswith(".D"):
                p.uniform_(0.5, 1.5)
            if name.endswith(("A_log", "dt_proj.bias")):
                p.uniform_(-1.0, 1.0)

    cfg = make_model_config(
        config.to_dict(), attn_backend, seq_len=_SEQ, parallelism=ParallelismConfig()
    )
    adapter = JambaModel.state_dict_adapter_cls(cfg, None)
    model = cfg.build()
    model.init_states()
    model.load_state_dict(adapter.from_hf(dict(hf.state_dict())))
    return hf, model.eval(), adapter


def _forward(model, ids, positions):
    return model(ids, positions, model._get_attention_metadata(positions))


def _ids(length, *, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(1, _VOCAB, (length,), generator=generator)


class _CausalSDPA(torch.nn.Module):
    """Causal attention over one document, for gradients on CPU."""

    def forward(self, q_THK, k_THK, v_THV, **kwargs):
        q, k, v = (x.transpose(0, 1) for x in (q_THK, k_THK, v_THV))
        out = F.scaled_dot_product_attention(
            q, k.expand_as(q), v.expand_as(q), is_causal=True
        )
        return out.transpose(0, 1)


class TestJamba(unittest.TestCase):
    def test_logits_match_hf(self):
        ids, positions = _ids(_SEQ, seed=1), torch.arange(_SEQ)
        hf, model, _ = _models("flex")
        with torch.no_grad():
            ref = hf(input_ids=ids[None], use_cache=False).logits[0]
            out = _forward(model, ids, positions)
        torch.testing.assert_close(out, ref, rtol=_RTOL, atol=_ATOL)

    def test_gradients_match_hf(self):
        # FlexAttention has no CPU backward and varlen no CPU kernel: SDPA.
        ids, positions = _ids(_SEQ, seed=1), torch.arange(_SEQ)
        hf, model, adapter = _models("flex")
        for layer in model.layers.values():
            if hasattr(layer, "attention"):
                layer.attention.inner_attention = _CausalSDPA()
        ref = hf(input_ids=ids[None], use_cache=False).logits[0]
        out = model(ids, positions)
        torch.testing.assert_close(out, ref, rtol=_RTOL, atol=_ATOL)

        F.cross_entropy(ref[:-1], ids[1:]).backward()
        F.cross_entropy(out[:-1], ids[1:]).backward()
        grads = adapter.to_hf({name: p.grad for name, p in model.named_parameters()})
        hf_params = dict(hf.named_parameters())
        self.assertEqual(set(grads), set(hf_params))
        for name, p in hf_params.items():
            torch.testing.assert_close(
                grads[name], p.grad, rtol=_RTOL, atol=_ATOL, msg=name
            )

    def test_moe_logits_gradients_and_round_trip_match_hf(self):
        ids, positions = _ids(_SEQ, seed=1), torch.arange(_SEQ)
        hf, model, adapter = _models("flex", num_experts=4)
        # MoE in the odd layers, both a Mamba one and an attention one.
        self.assertIn("layers.1.feed_forward.router.gate.weight", model.state_dict())
        self.assertIn("layers.0.feed_forward.w13.weight", model.state_dict())
        for layer in model.layers.values():
            if hasattr(layer, "attention"):
                layer.attention.inner_attention = _CausalSDPA()
        ref = hf(input_ids=ids[None], use_cache=False).logits[0]
        out = model(ids, positions)
        torch.testing.assert_close(out, ref, rtol=_RTOL, atol=_ATOL)

        F.cross_entropy(ref[:-1], ids[1:]).backward()
        F.cross_entropy(out[:-1], ids[1:]).backward()
        expected = adapter.from_hf({n: p.grad for n, p in hf.named_parameters()})
        for name, p in model.named_parameters():
            torch.testing.assert_close(
                p.grad, expected[name], rtol=_RTOL, atol=_ATOL, msg=name
            )

        back = adapter.to_hf(dict(model.state_dict()))
        self.assertIn("model.layers.3.feed_forward.experts.3.up_proj.weight", back)
        self.assertIn("model.layers.3.feed_forward.router.weight", back)
        again = adapter.from_hf(back)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(again[name], value, rtol=0, atol=0, msg=name)

    def test_unsupported_parallelism_rejected(self):
        model_config = make_model_config(
            _hf_config().to_dict(), seq_len=_SEQ, parallelism=ParallelismConfig()
        )
        with torch.device("meta"):
            model = model_config.build()
        for axis in ("tensor", "context", "expert"):
            with self.subTest(axis), self.assertRaises(NotImplementedError):
                model.parallelize(
                    parallelism_context=None,
                    precision=PrecisionConfig(),
                    parallelism=ParallelismConfig(**{f"{axis}_parallel_degree": 2}),
                    local_compile=LocalCompileConfig(),
                    activation_remat=None,
                    dump_folder="",
                )

    def test_released_mini(self):
        folder = Path(__file__).parent / "configs" / "AI21-Jamba2-Mini"
        cfg = build_model_config(
            "Mini", parallelism=ParallelismConfig(), hf_assets_path=str(folder)
        )
        with torch.device("meta"):
            model = cfg.build()
        # The released checkpoint's safetensors headers.
        self.assertEqual(sum(p.numel() for p in model.parameters()), 51_570_323_328)
        self.assertEqual(
            [i for i, layer in enumerate(cfg.layers) if hasattr(layer, "attention")],
            [4, 12, 20, 28],
        )
        moe = [
            i
            for i, layer in enumerate(cfg.layers)
            if hasattr(layer.feed_forward, "router")
        ]
        self.assertEqual(moe, list(range(1, 32, 2)))

    def test_activation_remat_keeps_gradients(self):
        ids, positions = _ids(_SEQ, seed=1), torch.arange(_SEQ)
        for policy, num_experts in (
            (DefaultActivationRematConfig, 1),
            (FullActivationRematConfig, 1),
            (DefaultActivationRematConfig, 4),
            (FullActivationRematConfig, 4),
        ):
            with self.subTest(policy.__name__, num_experts=num_experts):
                _, model, _ = _models("flex", num_experts)
                for layer in model.layers.values():
                    if hasattr(layer, "attention"):
                        layer.attention.inner_attention = _CausalSDPA()
                F.cross_entropy(model(ids, positions)[:-1], ids[1:]).backward()
                expected = {n: p.grad for n, p in model.named_parameters()}
                model.zero_grad(set_to_none=True)
                policy().apply(model)
                F.cross_entropy(model(ids, positions)[:-1], ids[1:]).backward()
                for name, p in model.named_parameters():
                    torch.testing.assert_close(
                        p.grad, expected[name], rtol=0, atol=0, msg=name
                    )

    def test_packed_documents_equal_each_alone(self):
        hf, model, _ = _models("flex")
        lengths = (1, 2, 17, 3, 9)
        ids = _ids(sum(lengths), seed=2)
        positions = torch.cat([torch.arange(n) for n in lengths])
        with torch.no_grad():
            packed = _forward(model, ids, positions)
            for doc, out in zip(ids.split(lengths), packed.split(lengths)):
                ref = hf(input_ids=doc[None], use_cache=False).logits[0]
                torch.testing.assert_close(out, ref, rtol=_RTOL, atol=_ATOL)
                alone = _forward(model, doc, torch.arange(len(doc)))
                torch.testing.assert_close(out, alone, rtol=_RTOL, atol=_ATOL)

    def test_round_trip_is_exact(self):
        hf, model, adapter = _models("flex")
        back = adapter.to_hf(dict(model.state_dict()))
        hf_state = hf.state_dict()
        # Tied: exported once, as the embedding.
        torch.testing.assert_close(
            hf_state.pop("lm_head.weight"),
            back["model.embed_tokens.weight"],
            rtol=0,
            atol=0,
        )
        self.assertEqual(set(back), set(hf_state))
        for name, value in hf_state.items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0, msg=name)
        again = adapter.from_hf(back)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(again[name], value, rtol=0, atol=0, msg=name)

    def test_released_config_matches_hf(self):
        folder = Path(__file__).parent / "configs" / "AI21-Jamba2-3B"
        cfg = build_model_config(
            "3B", parallelism=ParallelismConfig(), hf_assets_path=str(folder)
        )
        with torch.device("meta"):
            model = cfg.build()
            hf = JambaForCausalLM(JambaConfig.from_pretrained(folder))
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("3B", parallelism=ParallelismConfig())
        self.assertEqual(
            [i for i, layer in enumerate(cfg.layers) if hasattr(layer, "attention")],
            [7, 21],
        )
        total, _ = cfg.get_parameter_counts(model)
        self.assertEqual(total, sum(p.numel() for p in hf.parameters()))
        shapes = JambaModel.state_dict_adapter_cls(cfg, None).to_hf(model.state_dict())
        hf_shapes = {name: p.shape for name, p in hf.state_dict().items()}
        del hf_shapes["lm_head.weight"]  # tied
        self.assertEqual({name: p.shape for name, p in shapes.items()}, hf_shapes)

    def test_selective_scan_and_its_gradient(self):
        generator = torch.Generator().manual_seed(3)

        def rand(*shape):
            return torch.rand(*shape, dtype=torch.float64, generator=generator)

        for length in (1, 2, 3, 8, 13):
            dt, x = rand(length, 2), rand(length, 2)
            A, B, C = -rand(2, 3), rand(length, 3), rand(length, 3)
            start = torch.zeros(length, dtype=torch.bool)
            start[0] = start[length // 2] = True
            state, expected = torch.zeros(2, 3, dtype=torch.float64), []
            for t in range(length):
                if start[t]:
                    state = torch.zeros_like(state)
                state = torch.exp(A * dt[t, :, None]) * state + (
                    dt[t, :, None] * B[t] * x[t, :, None]
                )
                expected.append(state @ C[t])
            out = selective_scan(dt, A, B, C, x, start)
            torch.testing.assert_close(out, torch.stack(expected))
            inputs = [v.requires_grad_() for v in (dt, A, B, C, x)]
            torch.autograd.gradcheck(selective_scan, (*inputs, start))


if __name__ == "__main__":
    unittest.main()
