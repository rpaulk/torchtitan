# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Rnj-1: tiny random HF Gemma 3 text model vs ours, and the adapter round trip.

transformers' Gemma 3 builds no ``chunked_attention`` mask, so for Rnj-1.5 the HF
model gets the masks here, written out from vLLM's definition.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.rnj1 import build_model_config, Rnj1Model
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

SEQ, VOCAB, WINDOW = 40, 128, 16  # blocks of 8 tokens
FULL, CHUNKED = "full_attention", "chunked_attention"
YARN = dict(
    rope_type="yarn",
    rope_theta=10000.0,
    factor=4.0,
    original_max_position_embeddings=16,
    beta_fast=64.0,
    beta_slow=1.0,
)
TEXT = dict(
    vocab_size=VOCAB,
    hidden_size=64,
    intermediate_size=96,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    query_pre_attn_scalar=16,
    hidden_activation="gelu_pytorch_tanh",
    rms_norm_eps=1e-6,
    max_position_embeddings=SEQ,
    initializer_range=0.02,
    final_logit_softcapping=30.0,
    attn_logit_softcapping=None,
    sliding_window=WINDOW,
    pad_token_id=0,
)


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


class TestRnj1(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def _build(self, flavor, layer_types, config_changes):
        config = {
            "model_type": "gemma3_text",
            "num_hidden_layers": len(layer_types),
            "rope_theta": 10000.0,
            **TEXT,
            **config_changes,
        }
        (self.path / "config.json").write_text(json.dumps(config))
        cfg = build_model_config(
            flavor, parallelism=ParallelismConfig(), hf_assets_path=str(self.path)
        )
        model = cfg.build()
        model.init_states()
        return cfg, model

    def _hf(self, layer_types, rope):
        torch.manual_seed(0)
        hf = Gemma3ForCausalLM(
            Gemma3TextConfig(
                **TEXT,
                num_hidden_layers=len(layer_types),
                layer_types=layer_types,
                rope_parameters={t: dict(rope) for t in set(layer_types)},
                attn_implementation="sdpa",
            )
        ).eval()
        # HF's norms add one to the weight, so any nonzero value is visible.
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if "norm" in name:
                    p.uniform_(-0.5, 0.5)
        return hf

    def _masks(self, positions):
        """``[1, 1, T, T]`` bool masks, True where attention is allowed."""
        index = torch.arange(positions.numel())
        document = torch.cumsum((positions == 0).int(), 0)
        causal = (index[:, None] >= index[None, :]) & (
            document[:, None] == document[None, :]
        )
        block = positions // (WINDOW // 2)
        chunked = causal & (block[:, None] - block[None, :] <= 1)
        return {FULL: causal[None, None], CHUNKED: chunked[None, None]}

    def _check(self, flavor, layer_types, config_changes, rope, positions):
        hf = self._hf(layer_types, rope)
        cfg, model = self._build(flavor, layer_types, config_changes)
        adapter = Rnj1Model.state_dict_adapter_cls(cfg, None)
        state = dict(hf.state_dict())
        del state["lm_head.weight"]  # tied: the checkpoints do not store it
        model.load_state_dict(adapter.from_hf(state))

        torch.manual_seed(1)
        ids = torch.randint(1, VOCAB, (positions.numel(),))
        ref = hf(
            input_ids=ids[None],
            position_ids=positions[None],
            attention_mask=self._masks(positions),
            use_cache=False,
        ).logits[0]
        metadata = model._get_attention_metadata(positions)
        with torch.no_grad():
            out = model(ids, positions, metadata)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

        F.cross_entropy(ref[:-1], ids[1:]).backward()
        with mock.patch.object(
            FlexInnerAttention, "compiled_flex_attn", _sdpa_with_flex_mask
        ):
            out = model(ids, positions, metadata)
            F.cross_entropy(out[:-1], ids[1:]).backward()
        grads = adapter.to_hf({n: p.grad for n, p in model.named_parameters()})
        # HF's tied weight is one parameter under the embedding's name.
        expected = {n: p.grad for n, p in hf.named_parameters()}
        self.assertEqual(set(grads), set(expected))
        for name, value in expected.items():
            torch.testing.assert_close(
                grads[name], value, rtol=1e-3, atol=1e-6, msg=name
            )

        back = adapter.to_hf(dict(model.state_dict()))
        self.assertEqual(set(back), set(state))
        for name, value in state.items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)
        return ref

    def test_rnj1_global_layers(self):
        # Released layout: pattern 1 and the scaling in rope_scaling, whose
        # "attn_factor" HF does not read.
        scaling = {k: v for k, v in YARN.items() if k != "rope_theta"}
        self._check(
            "8B",
            [FULL] * 3,
            dict(
                sliding_window_pattern=1, rope_scaling={**scaling, "attn_factor": 1.0}
            ),
            YARN,
            torch.arange(SEQ),
        )

    def test_rnj15_block_local_layers_and_packed_documents(self):
        layer_types = [CHUNKED, CHUNKED, FULL]
        rope = {**YARN, "attention_factor": 1.0}
        changes = dict(
            layer_types=layer_types,
            rope_parameters={FULL: rope, CHUNKED: rope},
        )
        positions = torch.cat([torch.arange(29), torch.arange(SEQ - 29)])
        ref = self._check("1.5-8B", layer_types, changes, rope, positions)
        # The block mask hides something at these lengths.
        masks = self._masks(positions)
        self.assertFalse(torch.equal(masks[FULL], masks[CHUNKED]))
        self.assertEqual(ref.shape, (SEQ, VOCAB))

    def test_flavor_must_match_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "flavor"):
            self._build("1.5-8B", [FULL], dict(sliding_window_pattern=1))


if __name__ == "__main__":
    unittest.main()
