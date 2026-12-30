# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GPT-OSS: config.json handling, and a tiny random HF model vs ours."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import BatchWiseLoadBalanceLoss
from torchtitan.models.gpt_oss import build_model_config, GptOssModel
from torchtitan_recipes.models import gpt_oss as recipes
from transformers import GptOssConfig, GptOssForCausalLM

SEQ, VOCAB, PAD, WINDOW = 40, 128, 5, 8


def _tiny_hf(**kwargs) -> GptOssForCausalLM:
    torch.manual_seed(0)
    config = GptOssConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        sliding_window=WINDOW,
        layer_types=["sliding_attention", "full_attention"],
        max_position_embeddings=SEQ,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 150000.0,
            "factor": 4.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            # Below SEQ so that the YaRN ramp is exercised.
            "original_max_position_embeddings": 16,
            "truncate": False,
        },
        # Small enough for the clamps to bind.
        swiglu_limit=0.1,
        rms_norm_eps=1e-2,
        pad_token_id=PAD,
        tie_word_embeddings=False,
        attn_implementation="eager",
        **kwargs,
    )
    hf = GptOssForCausalLM(config)
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name or "sinks" in name:
                p.uniform_(0.5, 1.5)
            elif "bias" in name:
                p.normal_(std=0.1)
            else:
                p.normal_(std=0.2)
        hf.model.embed_tokens.weight[PAD].zero_()
    return hf


def _build(path: str, attn_backend: str = "flex", **kwargs):
    return build_model_config(
        "20b",
        parallelism=ParallelismConfig(),
        hf_assets_path=path,
        attn_backend=attn_backend,
        **kwargs,
    )


def _fp32_experts():
    """The routed experts always run in bf16; keep fp32 to compare the formulas."""
    return patch.object(torch.Tensor, "bfloat16", lambda self: self)


def _aux_losses(cfg) -> list:
    return list(cfg.traverse(BatchWiseLoadBalanceLoss.Config))


class _NaiveAttention(torch.nn.Module):
    def __init__(self, window: int | None):
        super().__init__()
        self.window = window

    def forward(self, q, k, v, *, scale, out_transform, **kwargs):
        rep = q.shape[1] // k.shape[1]
        k, v = (x.repeat_interleave(rep, dim=1) for x in (k, v))
        scores = torch.einsum("qhd,khd->qhk", q, k) * scale
        position = torch.arange(q.shape[0])
        distance = position[:, None] - position[None, :]
        visible = distance >= 0
        if self.window is not None:
            visible &= distance < self.window
        scores = scores.masked_fill(~visible[:, None, :], float("-inf"))
        out = torch.einsum("qhk,khd->qhd", scores.softmax(dim=-1), v)
        return out_transform(out, scores.logsumexp(dim=-1))


class TestMinervaeFlavor(unittest.TestCase):
    def test_builtin_settings_match_the_release(self):
        cfg = build_model_config("minervae-20b", parallelism=ParallelismConfig())
        self.assertEqual(cfg.vocab_size, 128064)
        self.assertEqual(cfg.tok_embeddings.padding_idx, 0)
        self.assertEqual(len(cfg.layers), 24)
        self.assertEqual(cfg.layers[0].feed_forward.num_experts, 32)
        self.assertEqual(cfg.layers[0].attention.sliding_window_size, 128)


class TestGptOss(unittest.TestCase):
    def test_config_is_read_from_config_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            _tiny_hf().config.save_pretrained(tmp)
            cfg = _build(tmp)
            balanced = _build(tmp, load_balance_loss_coeff=0.5)
        attention = [layer.attention for layer in cfg.layers]
        self.assertEqual([a.sliding_window_size for a in attention], [WINDOW, None])
        self.assertEqual(cfg.layers[0].attention_norm.eps, 1e-2)
        experts = cfg.layers[0].feed_forward.routed_experts
        self.assertEqual(experts.activation_fn.limit, 0.1)
        self.assertEqual(experts.w2.in_features, 48)
        self.assertEqual(cfg.tok_embeddings.padding_idx, PAD)
        self.assertEqual(attention[0].rope.scaling.original_seq_len, 16)
        self.assertEqual(cfg.max_context_length, SEQ)
        self.assertEqual(_aux_losses(cfg), [])
        self.assertEqual([x[1].coeff for x in _aux_losses(balanced)], [0.5, 0.5])

    def test_released_flavors_without_a_path(self):
        for flavor, layers, experts in (("20b", 24, 32), ("120b", 36, 128)):
            cfg = build_model_config(flavor, parallelism=ParallelismConfig())
            self.assertEqual(len(cfg.layers), layers)
            self.assertEqual(cfg.layers[1].feed_forward.num_experts, experts)
            self.assertEqual(cfg.vocab_size, 201088)
            self.assertTrue(_aux_losses(cfg))

    def test_unsupported_settings_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _tiny_hf(output_router_logits=True).config.save_pretrained(tmp)
            with self.assertRaisesRegex(NotImplementedError, "output_router_logits"):
                _build(tmp)

    def test_recipes(self):
        with tempfile.TemporaryDirectory() as tmp:
            _tiny_hf().config.save_pretrained(tmp)
            released = json.loads(Path(tmp, "config.json").read_text())
            released["max_position_embeddings"] = 131072
            Path(tmp, "config.json").write_text(json.dumps(released))
            for size in ("20b", "120b"):
                for kind in ("pretrain", "cpt", "sft", "lora"):
                    config = getattr(recipes, f"gpt_oss_{size}_{kind}")(tmp)
                    from_released = kind != "pretrain"
                    checkpointer = config.checkpointer
                    self.assertEqual(checkpointer.initial_load_in_hf, from_released)
                    self.assertEqual(
                        checkpointer.initial_load_in_hf_quantized, from_released
                    )
                    self.assertEqual(
                        checkpointer.initial_load_path, tmp if from_released else None
                    )
                    # The checkpointer's own validation.
                    checkpointer.__post_init__()
                    self.assertEqual(
                        bool(_aux_losses(config.model)), not from_released
                    )

    def _pair(self):
        hf = _tiny_hf()
        with tempfile.TemporaryDirectory() as tmp:
            hf.config.save_pretrained(tmp)
            cfg = _build(tmp)
        adapter = GptOssModel.state_dict_adapter_cls(cfg, None)
        model = cfg.build()
        model.init_states()
        state = adapter.from_hf(hf.state_dict())
        model.load_state_dict(state, strict=False)
        self.assertEqual(sorted(set(dict(model.named_parameters())) - set(state)), [])
        ids = torch.randint(10, VOCAB, (SEQ,))
        ids[3] = PAD
        return hf, model, adapter, ids

    def _check_logits_and_gradients(self, hf, model, adapter, ids):
        hf.train()
        model.train()
        positions = torch.arange(SEQ, device=ids.device)
        with _fp32_experts():
            ref = hf(ids[None], use_cache=False).logits[0]
            out = model(ids, positions, model._get_attention_metadata(positions))
            torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
            weight = torch.randn_like(ref)
            (ref * weight).sum().backward()
            (out * weight).sum().backward()
        hf_grads = adapter.from_hf({n: p.grad for n, p in hf.named_parameters()})
        for name, p in model.named_parameters():
            torch.testing.assert_close(
                p.grad, hf_grads[name], atol=1e-3, rtol=1e-3, msg=name
            )

    def test_round_trip(self):
        hf, model, adapter, _ = self._pair()
        self.assertEqual(
            sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in hf.parameters()),
        )
        back = adapter.to_hf(dict(model.state_dict()))
        self.assertEqual(sorted(back), sorted(hf.state_dict()))
        for key, value in hf.state_dict().items():
            torch.testing.assert_close(back[key], value, rtol=0, atol=0, msg=key)

    def test_logits_and_gradients_match_hf_on_cpu(self):
        # No attention backend returns the softmax lse on CPU, so a reference
        # one stands in; everything around it is the real model.
        hf, model, adapter, ids = self._pair()
        for layer, window in zip(model.layers.values(), (WINDOW, None), strict=True):
            layer.attention.inner_attention = _NaiveAttention(window)
        self._check_logits_and_gradients(hf, model, adapter, ids)

    @unittest.skipUnless(torch.cuda.is_available(), "FlexAttention backward on GPU")
    def test_flex_logits_and_gradients_match_hf(self):
        hf, model, adapter, ids = self._pair()
        self._check_logits_and_gradients(hf.cuda(), model.cuda(), adapter, ids.cuda())


if __name__ == "__main__":
    unittest.main()
