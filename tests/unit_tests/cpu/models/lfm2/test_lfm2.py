# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""LFM2: tiny random HF model vs ours, and the adapter round trip."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.lfm2 import build_model_config, Lfm2Model
from torchtitan.models.lfm2.model import Lfm2ShortConv
from transformers import (
    Lfm2Config,
    Lfm2ForCausalLM,
    Lfm2MoeConfig,
    Lfm2MoeForCausalLM,
)


# Copies of released config.json files.
CONFIGS = Path(__file__).parent / "configs"
SEQ, VOCAB = 40, 128
LAYER_TYPES = ["conv", "full_attention", "conv", "conv", "full_attention"]


def _released(name: str = "LFM2.5-1.2B-Instruct") -> dict:
    return json.loads((CONFIGS / name / "config.json").read_text())


def _build(hf: dict, **kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "config.json").write_text(json.dumps(hf))
        return build_model_config(
            "1.2B", parallelism=ParallelismConfig(), hf_assets_path=tmp, **kwargs
        )


def _tiny_settings(**overrides) -> dict:
    settings = dict(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=len(LAYER_TYPES),
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=SEQ,
        norm_eps=1e-5,
        initializer_range=0.02,
        pad_token_id=0,
        layer_types=LAYER_TYPES,
        block_multiple_of=16,
        conv_L_cache=3,
        conv_bias=False,
    )
    settings.update(overrides)
    return settings


def _tiny_pair(backend: str = "flex", *, tie: bool = True, **overrides):
    """A random HF model, our model loaded from it, and our adapter."""
    torch.manual_seed(0)
    settings = _tiny_settings(**overrides)
    hf = (
        Lfm2ForCausalLM(
            Lfm2Config(
                **settings,
                rope_parameters={"rope_type": "default", "rope_theta": 1_000_000},
                tie_word_embeddings=tie,
                attn_implementation="sdpa",
                dtype=torch.float32,
            )
        )
        .float()
        .eval()
    )
    # Ones-initialized norms would hide a permutation mistake.
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)

    cfg = _build(
        {**settings, "rope_theta": 1_000_000, "tie_embedding": tie},
        attn_backend=backend,
    )
    adapter = Lfm2Model.state_dict_adapter_cls(cfg, None)
    model = cfg.build()
    model.init_states()
    missing, unexpected = model.load_state_dict(
        adapter.from_hf(dict(hf.state_dict())), strict=False
    )
    assert unexpected == []
    assert [n for n in missing if n in dict(model.named_parameters())] == []
    return hf, model.eval(), adapter


class _CausalSDPA(torch.nn.Module):
    """Causal SDPA for one document: neither FlexAttention backward nor varlen
    attention runs on CPU."""

    def forward(self, q, k, v, **kwargs):
        q, k, v = (t.transpose(0, 1) for t in (q, k, v))
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True
        )
        return out.transpose(0, 1)


def _forward(model, ids, positions, **kwargs):
    metadata = model._get_attention_metadata(positions, **kwargs)
    return model(ids, positions, metadata, **kwargs)


def _tiny_moe_pair(**overrides):
    """A random HF ``lfm2_moe`` model, ours loaded from it, and our adapter."""
    torch.manual_seed(0)
    settings = _tiny_settings(
        num_dense_layers=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=48,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        use_expert_bias=True,
        **overrides,
    )
    del settings["block_multiple_of"]
    hf = (
        Lfm2MoeForCausalLM(
            Lfm2MoeConfig(
                **settings,
                rope_parameters={"rope_type": "default", "rope_theta": 1_000_000},
                tie_word_embeddings=True,
                attn_implementation="sdpa",
                dtype=torch.float32,
            )
        )
        .float()
        .eval()
    )
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
            if name.endswith(("gate.weight", "gate_up_proj", "down_proj")):
                p.normal_(std=0.2)
        # Large enough to change which experts are chosen.
        for name, b in hf.named_buffers():
            if name.endswith("expert_bias"):
                b.uniform_(-0.5, 0.5)

    cfg = _build(
        {
            **settings,
            "model_type": "lfm2_moe",
            "rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000},
            "tie_word_embeddings": True,
        },
        attn_backend="flex",
    )
    adapter = Lfm2Model.state_dict_adapter_cls(cfg, None)
    model = cfg.build()
    model.init_states()
    missing, unexpected = model.load_state_dict(
        adapter.from_hf(dict(hf.state_dict())), strict=False
    )
    assert unexpected == []
    # The tied lm_head is the embedding.
    assert set(missing) <= {"lm_head.weight"}, missing
    return hf, model.eval(), adapter


class TestLfm2(unittest.TestCase):
    def test_released_sizes(self):
        # Parameter counts of the released checkpoints' safetensors headers.
        sizes = {
            "230M": ("LFM2.5-230M", 229_693_184),
            "350M": ("LFM2.5-350M", 354_483_968),
            "2.6B": ("LFM2.5-2.6B", 2_697_198_592),
            "8B-A1B": ("LFM2.5-8B-A1B", 8_467_856_128),
            "24B-A2B": ("LFM2.5-24B-A2B", 23_971_585_280),
        }
        for flavor, (folder, count) in sizes.items():
            with self.subTest(flavor), torch.device("meta"):
                cfg = build_model_config(
                    flavor,
                    parallelism=ParallelismConfig(),
                    hf_assets_path=str(CONFIGS / folder),
                    seq_len=16,
                )
                model = cfg.build()
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                hf = _released(folder)
                cls = (
                    (Lfm2MoeConfig, Lfm2MoeForCausalLM)
                    if hf["model_type"] == "lfm2_moe"
                    else (Lfm2Config, Lfm2ForCausalLM)
                )
                reference = cls[1](cls[0].from_pretrained(CONFIGS / folder))
                adapter = Lfm2Model.state_dict_adapter_cls(cfg, None)
                ours = adapter.to_hf(model.state_dict())
                expected = {
                    k for k, _ in reference.named_parameters() if "experts" not in k
                }
                self.assertLessEqual(expected, set(ours))

    def test_moe_logits_gradients_and_round_trip_match_hf(self):
        hf, model, adapter = _tiny_moe_pair()
        for layer in model.layers.values():
            if not layer.is_conv:
                layer.attention.inner_attention = _CausalSDPA()
        ids = torch.randint(1, VOCAB, (1, SEQ))
        ref = hf(input_ids=ids, use_cache=False).logits[0]
        out = _forward(model, ids[0], torch.arange(SEQ))
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        probe = torch.randn_like(ref)
        (ref * probe).sum().backward()
        (out * probe).sum().backward()
        expected = adapter.from_hf({n: p.grad for n, p in hf.named_parameters()})
        for name, p in model.named_parameters():
            atol = max(1e-5, 1e-6 * expected[name].abs().max().item())
            torch.testing.assert_close(
                p.grad, expected[name], rtol=1e-4, atol=atol, msg=name
            )

        # The export holds each expert on its own, as the released files do.
        back = adapter.to_hf(dict(model.state_dict()))
        self.assertIn("model.layers.2.feed_forward.experts.3.w3.weight", back)
        self.assertIn("model.layers.2.feed_forward.expert_bias", back)
        again = adapter.from_hf(back)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(again[name], value, rtol=0, atol=0, msg=name)

    def test_expert_bias_is_frozen(self):
        cfg = build_model_config(
            "8B-A1B",
            parallelism=ParallelismConfig(),
            hf_assets_path=str(CONFIGS / "LFM2.5-8B-A1B"),
        )
        moe = cfg.layers[2].feed_forward
        self.assertTrue(moe.freeze_expert_bias)
        self.assertIsNotNone(moe.load_balance_coeff)
        self.assertEqual(moe.router.route_norm_epsilon, 1e-6)
        self.assertFalse(hasattr(cfg.layers[1].feed_forward, "router"))

    def test_released_flavors(self):
        for name in ("LFM2.5-1.2B-Instruct", "LFM2-1.2B"):
            with self.subTest(name):
                cfg = build_model_config(
                    "1.2B",
                    parallelism=ParallelismConfig(),
                    hf_assets_path=str(CONFIGS / name),
                )
                self.assertEqual(len(cfg.layers), 16)
                full = [
                    i
                    for i, layer in enumerate(cfg.layers)
                    if not isinstance(layer.attention, Lfm2ShortConv.Config)
                ]
                self.assertEqual(full, [2, 5, 8, 10, 12, 14])
                attention = cfg.layers[2].attention
                self.assertEqual((attention.n_heads, attention.n_kv_heads), (32, 8))
                self.assertEqual(attention.rope.theta, 1_000_000)
                self.assertEqual(cfg.layers[0].feed_forward.w2.in_features, 8192)
                self.assertEqual((cfg.dim, cfg.vocab_size), (2048, 65536))
                self.assertEqual(cfg.max_context_length, 128000)
                self.assertTrue(cfg.enable_weight_tying)

    def test_parameter_count(self):
        with torch.device("meta"):
            cfg = build_model_config(
                "1.2B",
                parallelism=ParallelismConfig(),
                hf_assets_path=str(CONFIGS / "LFM2.5-1.2B-Instruct"),
                seq_len=16,
            )
            model = cfg.build()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_170_340_608)

    def test_settings_follow_config_json(self):
        hf = _released("LFM2-1.2B")
        hf.update(
            num_hidden_layers=3,
            full_attn_idxs=[1],
            block_ff_dim=96,
            block_multiple_of=10,
            block_ffn_dim_multiplier=1.5,
            norm_eps=1e-3,
            conv_L_cache=5,
            pad_token_id=5,
            rope_theta=1234,
            tie_embedding=False,
            max_position_embeddings=512,
        )
        cfg = _build(hf)
        self.assertEqual(len(cfg.layers), 3)
        conv, attn = cfg.layers[0].attention, cfg.layers[1].attention
        self.assertEqual(conv.conv.kernel_size, 5)
        self.assertEqual(attn.rope.theta, 1234)
        self.assertEqual(cfg.layers[0].feed_forward.w2.in_features, 100)
        self.assertEqual(cfg.norm.eps, 1e-3)
        self.assertEqual(cfg.tok_embeddings.padding_idx, 5)
        self.assertFalse(cfg.enable_weight_tying)
        with self.assertRaisesRegex(ValueError, "exceeds max context"):
            _build(hf, seq_len=513)

        saved = Lfm2Config(**_tiny_settings()).to_dict()
        self.assertIn("rope_parameters", saved)
        self.assertNotIn("rope_theta", saved)
        cfg = _build(saved)
        self.assertEqual(len(cfg.layers), len(LAYER_TYPES))
        # HF's own module sizes.
        hf_model = Lfm2ForCausalLM(Lfm2Config(**saved))
        self.assertEqual(
            cfg.layers[0].feed_forward.w2.in_features,
            hf_model.model.layers[0].feed_forward.w2.in_features,
        )

    def test_unsupported(self):
        hf = _released()
        with self.assertRaisesRegex(NotImplementedError, "rope_type"):
            _build({**hf, "rope_parameters": {"rope_type": "yarn", "rope_theta": 1}})
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("1.2B", parallelism=ParallelismConfig())

    def test_logits_and_gradients_match_hf(self):
        for tie in (True, False):
            with self.subTest(tie=tie):
                hf, model, adapter = _tiny_pair(tie=tie)
                for layer in model.layers.values():
                    if not layer.is_conv:
                        layer.attention.inner_attention = _CausalSDPA()
                ids = torch.randint(1, VOCAB, (1, SEQ))
                ref = hf(input_ids=ids, use_cache=False).logits[0]
                out = _forward(model, ids[0], torch.arange(SEQ))
                torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

                probe = torch.randn_like(ref)
                (ref * probe).sum().backward()
                (out * probe).sum().backward()
                grads = {n: p.grad for n, p in model.named_parameters()}
                ours = adapter.to_hf(grads)
                for name, p in hf.named_parameters():
                    # The tied embedding grad sums two large terms: allow fp32
                    # roundoff relative to the tensor's largest entry.
                    atol = max(1e-5, 1e-6 * p.grad.abs().max().item())
                    torch.testing.assert_close(ours[name], p.grad, rtol=1e-4, atol=atol)

    def test_longer_conv_kernel(self):
        hf, model, _ = _tiny_pair(conv_L_cache=5)
        ids = torch.randint(1, VOCAB, (1, SEQ))
        with torch.no_grad():
            torch.testing.assert_close(
                _forward(model, ids[0], torch.arange(SEQ)),
                hf(input_ids=ids, use_cache=False).logits[0],
                rtol=1e-4,
                atol=1e-5,
            )

    def test_conv_bias(self):
        hf, model, adapter = _tiny_pair(conv_bias=True)
        # HF zero-initializes biases, which would hide a missing one.
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if name.endswith("bias"):
                    p.uniform_(-0.5, 0.5)
        model.load_state_dict(adapter.from_hf(dict(hf.state_dict())), strict=False)
        ids = torch.randint(1, VOCAB, (1, SEQ))
        with torch.no_grad():
            torch.testing.assert_close(
                _forward(model, ids[0], torch.arange(SEQ)),
                hf(input_ids=ids, use_cache=False).logits[0],
                rtol=1e-4,
                atol=1e-5,
            )
        back = adapter.to_hf(dict(model.state_dict()))
        for name, value in hf.state_dict().items():
            if name != "lm_head.weight":
                torch.testing.assert_close(back[name], value, rtol=0, atol=0)

    def test_packed_documents_and_padding_match_hf(self):
        hf, model, _ = _tiny_pair()
        lengths, pad = (17, 1, 14), 8
        docs = [torch.randint(1, VOCAB, (n,)) for n in lengths]
        ids = torch.cat([*docs, torch.zeros(pad, dtype=torch.long)])
        positions = torch.cat([torch.arange(n) for n in (*lengths, pad)])
        padding_mask = torch.arange(len(ids)) >= sum(lengths)
        with torch.no_grad():
            out = _forward(model, ids, positions, padding_mask=padding_mask)
            start = 0
            for doc in docs:
                ref = hf(input_ids=doc[None], use_cache=False).logits[0]
                torch.testing.assert_close(
                    out[start : start + len(doc)], ref, rtol=1e-4, atol=1e-5
                )
                start += len(doc)

    def test_round_trip(self):
        for tie in (True, False):
            with self.subTest(tie=tie):
                hf, model, adapter = _tiny_pair(tie=tie)
                back = adapter.to_hf(dict(model.state_dict()))
                # A tied lm_head is stored once, as the embedding.
                expected = {
                    k: v
                    for k, v in hf.state_dict().items()
                    if not (tie and k == "lm_head.weight")
                }
                self.assertEqual(set(back), set(expected))
                for name, value in expected.items():
                    torch.testing.assert_close(back[name], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
