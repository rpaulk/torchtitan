# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OLMo 3: gradients match HF in fp32 on a tiny random model.

Real-weight bf16 gradient errors against fp32 move several-fold with a one-ulp
weight change, so only fp32 can show whether the backward itself is right.
FlexAttention has no CPU backward, hence a GPU test.
"""

import unittest

import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.olmo3 import Olmo3Model
from torchtitan.models.olmo3.flavors import make_model_config
from transformers import Olmo3Config, Olmo3ForCausalLM

SEQ, VOCAB, WINDOW, ORIGINAL = 40, 128, 8, 16


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestOlmo3Gradients(unittest.TestCase):
    def test_flex_gradients_match_hf(self):
        # kv == heads is the 7B layout; fewer kv heads is the 32B layout.
        for kv in (4, 2):
            with self.subTest(kv=kv):
                self._check(kv)

    def _check(self, kv):
        torch.manual_seed(0)
        hf = Olmo3ForCausalLM(
            Olmo3Config(
                vocab_size=VOCAB,
                hidden_size=64,
                intermediate_size=96,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=kv,
                rms_norm_eps=1e-6,
                max_position_embeddings=SEQ,
                sliding_window=WINDOW,
                layer_types=["sliding_attention"] * 3 + ["full_attention"],
                rope_parameters={
                    "sliding_attention": {"rope_type": "default", "rope_theta": 500000},
                    "full_attention": {
                        "rope_type": "yarn",
                        "rope_theta": 500000,
                        "factor": 8.0,
                        "beta_fast": 32.0,
                        "beta_slow": 1.0,
                        "original_max_position_embeddings": ORIGINAL,
                    },
                },
                tie_word_embeddings=False,
                attn_implementation="sdpa",
            )
        )
        # Ones-initialized norms would hide a permutation mistake.
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if "norm" in name:
                    p.uniform_(0.5, 1.5)
        hf.cuda()

        cfg = make_model_config(
            "flex",
            seq_len=SEQ,
            parallelism=ParallelismConfig(),
            dim=64,
            n_layers=4,
            n_heads=4,
            n_kv_heads=kv,
            hidden_dim=96,
            vocab_size=VOCAB,
            sliding_window=WINDOW,
            yarn_original_seq_len=ORIGINAL,
        )
        adapter = Olmo3Model.state_dict_adapter_cls(cfg, None)
        with torch.device("cuda"):
            model = cfg.build()
            model.init_states()
        model.load_state_dict(adapter.from_hf(dict(hf.state_dict())), strict=False)

        ids = torch.randint(0, VOCAB, (1, SEQ), device="cuda")
        positions = torch.arange(SEQ, device="cuda")
        ref = hf(input_ids=ids, use_cache=False).logits[0]
        out = model(ids[0], positions, model._get_attention_metadata(positions))
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

        weights = torch.randn_like(ref)
        (ref * weights).sum().backward()
        (out * weights).sum().backward()
        ref_grads = adapter.from_hf({n: p.grad for n, p in hf.named_parameters()})
        for name, p in model.named_parameters():
            with self.subTest(param=name):
                error = (p.grad - ref_grads[name]).norm()
                self.assertLess(error.item(), 1e-4 * ref_grads[name].norm().item())


if __name__ == "__main__":
    unittest.main()
