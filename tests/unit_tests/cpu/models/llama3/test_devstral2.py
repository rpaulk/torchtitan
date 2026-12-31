# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mistral Medium 3.5 (Ministral3 text + Pixtral) vs a tiny random HF model, and
the FP8 load."""

"""Devstral Small 2 (llama3/mistral3.py): tiny HF Ministral3 vs ours, and the
adapter round trip. YaRN with llama-4 query scaling, both mscales, no
pad_token_id, and the ``language_model.`` key layout."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.llama3.mistral3 import build_model_config, Mistral3Model
from transformers import Ministral3Config, Ministral3ForCausalLM

SEQ, VOCAB = 48, 128
TEXT = dict(
    model_type="ministral3",
    vocab_size=VOCAB,
    hidden_size=80,
    intermediate_size=96,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    hidden_act="silu",
    rms_norm_eps=1e-5,
    max_position_embeddings=SEQ,
    initializer_range=0.02,
    tie_word_embeddings=False,
    sliding_window=None,
    # A short original context, so that both scalings take effect.
    rope_parameters=dict(
        rope_type="yarn",
        rope_theta=1e4,
        factor=4.0,
        original_max_position_embeddings=12,
        beta_fast=32.0,
        beta_slow=1.0,
        mscale=1.0,
        mscale_all_dim=1.0,
        llama_4_scaling_beta=0.1,
    ),
)


class TestDevstral2(unittest.TestCase):
    def test_logits_and_round_trip_match_hf(self):
        torch.manual_seed(0)
        config = Ministral3Config(**TEXT, pad_token_id=11)
        config._attn_implementation = "sdpa"
        hf = Ministral3ForCausalLM(config).eval()
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if "norm" in name:
                    p.uniform_(0.5, 1.5)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps({"text_config": TEXT}))
            cfg = build_model_config(
                "devstral2_small_24B",
                parallelism=ParallelismConfig(),
                attn_backend="flex",
                hf_assets_path=tmp,
            )
            adapter = Mistral3Model.state_dict_adapter_cls(cfg, None)
        self.assertEqual(cfg.tok_embeddings.padding_idx, 11)
        released = {"language_model." + k: v for k, v in hf.state_dict().items()}
        model = cfg.build()
        model.init_states()
        model.load_state_dict(adapter.from_hf(dict(released)), strict=False)
        ids = torch.randint(12, VOCAB, (SEQ,))
        positions = torch.arange(SEQ)
        with torch.no_grad():
            ref = hf(input_ids=ids[None], use_cache=False).logits[0]
            out = model.eval()(
                ids, positions, model._get_attention_metadata(positions)
            )
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        back = adapter.to_hf(dict(model.state_dict()))
        self.assertEqual(set(back), set(released))
        for name, value in released.items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
