# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Apertus: tiny random HF model vs ours, and the adapter round trip."""

import unittest

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.apertus import ApertusModel
from torchtitan.models.apertus.flavors import make_model_config
from transformers import ApertusConfig, ApertusForCausalLM


class TestApertus(unittest.TestCase):
    def test_logits_and_round_trip_match_hf(self):
        torch.manual_seed(0)
        seq, vocab, original = 40, 128, 16
        hf = ApertusForCausalLM(
            ApertusConfig(
                vocab_size=vocab,
                hidden_size=64,
                intermediate_size=96,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                rms_norm_eps=1e-5,
                max_position_embeddings=seq,
                pad_token_id=3,
                rope_parameters={
                    "rope_type": "llama3",
                    "rope_theta": 12_000_000,
                    "factor": 8.0,
                    "low_freq_factor": 1.0,
                    "high_freq_factor": 4.0,
                    "original_max_position_embeddings": original,
                },
                tie_word_embeddings=False,
                attn_implementation="sdpa",
                dtype=torch.float32,
            )
        ).float().eval()
        # Ones-initialized norms would hide a permutation mistake.
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if "norm" in name:
                    p.uniform_(0.5, 1.5)
                if "alpha" in name:
                    p.uniform_(-0.5, 0.5)

        cfg = make_model_config(
            "flex",
            seq_len=seq,
            parallelism=ParallelismConfig(),
            dim=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            hidden_dim=96,
            vocab_size=vocab,
            original_seq_len=original,
        )
        adapter = ApertusModel.state_dict_adapter_cls(cfg, None)
        model = cfg.build()
        model.init_states()
        missing, unexpected = model.load_state_dict(
            adapter.from_hf(dict(hf.state_dict())), strict=False
        )
        self.assertEqual(unexpected, [])
        self.assertEqual([n for n in missing if n in dict(model.named_parameters())], [])
        model.eval()

        ids = torch.randint(4, vocab, (1, seq))
        positions = torch.arange(seq)
        with torch.no_grad():
            ref = hf(input_ids=ids, use_cache=False).logits[0]
            out = model(ids[0], positions, model._get_attention_metadata(positions))
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        back = adapter.to_hf(dict(model.state_dict()))
        for name, value in hf.state_dict().items():
            torch.testing.assert_close(back[name], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
