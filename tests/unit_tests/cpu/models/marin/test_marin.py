# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Marin: tiny random HF Llama and Qwen3 models vs ours, and the adapter round trip."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.marin import build_model_config
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

SEQ, VOCAB = 40, 128
# A short original length puts some frequencies into each Llama 3 scaling band.
ROPE = dict(
    rope_type="llama3",
    factor=8.0,
    low_freq_factor=1.0,
    high_freq_factor=4.0,
    original_max_position_embeddings=16,
)
TEXT = dict(
    vocab_size=VOCAB,
    hidden_size=80,
    intermediate_size=96,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    hidden_act="silu",
    rms_norm_eps=1e-5,
    max_position_embeddings=SEQ,
    initializer_range=0.02,
    attention_bias=False,
)
# flavor -> (model_type, layers, HF config class, HF model class)
FLAVORS = {
    "8B": ("llama", 32, LlamaConfig, LlamaForCausalLM),
    "32B": ("qwen3", 64, Qwen3Config, Qwen3ForCausalLM),
}


def _sdpa_with_flex_mask(q, k, v, *, block_mask, scale, enable_gqa, **kwargs):
    """Stands in for flex_attention, which has no CPU backward: SDPA with the
    model's own mask function on every (query, key) pair. (``to_dense`` of a
    compiled BlockMask does not hold the mask.)"""
    index = torch.arange(q.shape[-2])
    zero = torch.zeros((), dtype=torch.long)
    mask = block_mask.mask_mod(zero, zero, index[:, None], index[None, :])
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, scale=scale, enable_gqa=enable_gqa
    )
    return out, None


class TestMarin(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def _write_config(self, flavor, **changes):
        model_type = FLAVORS[flavor][0]
        config = {
            "model_type": model_type,
            "num_hidden_layers": 2,
            "rope_theta": 500000.0,
            "rope_scaling": ROPE,
            **TEXT,
            **changes,
        }
        (self.path / "config.json").write_text(json.dumps(config))

    def _config(self, flavor):
        return build_model_config(
            flavor, parallelism=ParallelismConfig(), hf_assets_path=str(self.path)
        )

    def _hf(self, flavor):
        _, _, config_cls, model_cls = FLAVORS[flavor]
        torch.manual_seed(0)
        hf = model_cls(
            config_cls(
                **TEXT,
                num_hidden_layers=2,
                rope_parameters={**ROPE, "rope_theta": 500000.0},
                tie_word_embeddings=False,
                attn_implementation="sdpa",
            )
        ).eval()
        # Ones-initialized norms would hide a weight mix-up.
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if "norm" in name:
                    p.uniform_(0.5, 1.5)
        return hf

    def test_logits_grads_and_round_trip_match_hf(self):
        for flavor in FLAVORS:
            with self.subTest(flavor=flavor):
                hf = self._hf(flavor)
                self._write_config(flavor)
                cfg = self._config(flavor)
                adapter = self._model_cls(cfg).state_dict_adapter_cls(cfg, None)
                model = cfg.build()
                model.init_states()
                model.load_state_dict(adapter.from_hf(dict(hf.state_dict())))

                torch.manual_seed(1)
                ids = torch.randint(0, VOCAB, (SEQ,))
                positions = torch.arange(SEQ)
                ref = hf(input_ids=ids[None], use_cache=False).logits[0]
                metadata = model._get_attention_metadata(positions)
                with torch.no_grad():
                    out = model(ids, positions, metadata)
                torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

                F.cross_entropy(ref[:-1], ids[1:]).backward()
                with mock.patch.object(
                    FlexInnerAttention, "compiled_flex_attn", _sdpa_with_flex_mask
                ):
                    out = model(ids, positions, metadata)
                    F.cross_entropy(out[:-1], ids[1:]).backward()
                grads = adapter.to_hf(
                    {n: p.grad for n, p in model.named_parameters()}
                )
                expected = {n: p.grad for n, p in hf.named_parameters()}
                self.assertEqual(set(grads), set(expected))
                for name, value in expected.items():
                    torch.testing.assert_close(
                        grads[name], value, rtol=1e-3, atol=1e-6, msg=name
                    )

                back = adapter.to_hf(dict(model.state_dict()))
                self.assertEqual(set(back), set(hf.state_dict()))
                for name, value in hf.state_dict().items():
                    torch.testing.assert_close(back[name], value, rtol=0, atol=0)

    def _model_cls(self, cfg):
        # The Config class is nested in its model class.
        from torchtitan.models.llama3.model import Llama3Model
        from torchtitan.models.qwen3.model import Qwen3Model

        return Llama3Model if isinstance(cfg, Llama3Model.Config) else Qwen3Model

    def test_config_is_read_from_checkpoint(self):
        self._write_config("32B", num_hidden_layers=3)
        cfg = self._config("32B")
        attention = cfg.layers[0].attention
        self.assertEqual(len(cfg.layers), 3)
        self.assertEqual(attention.head_dim, 16)
        self.assertEqual(attention.rope.theta, 500000.0)
        self.assertEqual(attention.rope.scaling.factor, 8.0)
        self.assertEqual(attention.qk_norm.eps, 1e-5)
        with self.assertRaisesRegex(ValueError, "llama"):
            self._config("8B")
        with self.assertRaisesRegex(ValueError, "config.json"):
            build_model_config("8B", parallelism=ParallelismConfig())


if __name__ == "__main__":
    unittest.main()
