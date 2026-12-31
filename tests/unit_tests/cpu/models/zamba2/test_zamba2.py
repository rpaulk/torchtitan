# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Zamba2: tiny random HF model vs ours, packed documents, remat and the round trip."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from torchtitan.config import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.zamba2 import build_model_config, Zamba2Model
from torchtitan.models.zamba2.flavors import make_model_config
from transformers import Zamba2Config, Zamba2ForCausalLM

# A copy of the released config.json.
RELEASED = Path(__file__).parent / "configs" / "Zamba2-2.7B"
SEQ, VOCAB, CHUNK = 40, 128, 8
# Two shared blocks used three and two times, with a Mamba-only layer first and last.
BLOCK_TYPES = ["mamba", "hybrid", "hybrid", "mamba", "hybrid", "hybrid", "hybrid"]


def _tiny(**overrides) -> dict:
    """The released config.json, shrunk."""
    hf = json.loads((RELEASED / "config.json").read_text())
    hf.update(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=len(BLOCK_TYPES),
        layers_block_type=BLOCK_TYPES,
        num_attention_heads=4,
        num_key_value_heads=4,
        adapter_rank=6,
        n_mamba_heads=4,
        mamba_d_state=16,
        chunk_size=CHUNK,
        max_position_embeddings=SEQ,
    )
    # Derived from the sizes above.
    for key in (
        "attention_head_dim",
        "attention_hidden_size",
        "hybrid_layer_ids",
        "mamba_headdim",
    ):
        del hf[key]
    hf.update(overrides)
    return hf


def _pair(cfg_dict: dict):
    """The HF model and ours holding its weights."""
    torch.manual_seed(0)
    hf = Zamba2ForCausalLM(Zamba2Config(**cfg_dict, attn_implementation="sdpa")).eval()
    # Initial values such as ones hide mistakes.
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name or name.endswith(("mamba.D", "dt_bias", "A_log")):
                p.uniform_(0.5, 1.5)
    cfg = make_model_config(cfg_dict, seq_len=SEQ, parallelism=ParallelismConfig())
    model = cfg.build()
    model.init_states()
    adapter = Zamba2Model.state_dict_adapter_cls(cfg, None)
    missing, unexpected = model.load_state_dict(
        adapter.from_hf(dict(hf.state_dict())), strict=False
    )
    assert not unexpected, unexpected
    assert not [n for n in missing if n in dict(model.named_parameters())], missing
    return hf, model.eval(), adapter


class _CausalAttention(torch.nn.Module):
    """FlexAttention has no CPU backward; gradients use this causal SDPA instead."""

    def forward(self, q, k, v, *, attention_metadata, scale, enable_gqa):
        del attention_metadata
        q, k, v = (t.transpose(0, 1) for t in (q, k, v))
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa
        ).transpose(0, 1)


def _use_causal_attention(model) -> None:
    for block in model.shared_blocks.values():
        block.attention.inner_attention = _CausalAttention()


def _ours(model, ids, positions):
    return model(ids, positions, model._get_attention_metadata(positions))


def _ours_causal(model, ids, positions):
    """One document only; the metadata is unused."""
    return model(ids, positions, {_CausalAttention: None})


class TestZamba2(unittest.TestCase):
    def test_unsupported_parallelism_rejected(self):
        model_config = make_model_config(
            _tiny(), seq_len=SEQ, parallelism=ParallelismConfig()
        )
        with torch.device("meta"):
            model = model_config.build()
        for axis in ("tensor", "context", "pipeline"):
            with self.subTest(axis), self.assertRaises(NotImplementedError):
                model.parallelize(
                    parallelism_context=None,
                    precision=PrecisionConfig(),
                    parallelism=ParallelismConfig(**{f"{axis}_parallel_degree": 2}),
                    local_compile=LocalCompileConfig(),
                    activation_remat=None,
                    dump_folder="",
                )

    def test_released_size_and_errors(self):
        cfg = build_model_config(
            "2.7B", parallelism=ParallelismConfig(), hf_assets_path=str(RELEASED)
        )
        with self.assertRaisesRegex(NotImplementedError, "tie_word_embeddings"):
            make_model_config(
                _tiny(tie_word_embeddings=False),
                seq_len=SEQ,
                parallelism=ParallelismConfig(),
            )
        with torch.device("meta"):
            model = cfg.build()
            hf = Zamba2ForCausalLM(Zamba2Config.from_pretrained(RELEASED))
        total = sum(p.numel() for p in model.parameters())
        self.assertEqual(total, sum(p.numel() for p in hf.parameters()))
        self.assertEqual(total, 2_662_214_560)
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("2.7B", parallelism=ParallelismConfig())
        with self.assertRaisesRegex(ValueError, "exceeds max context"):
            build_model_config(
                "2.7B",
                parallelism=ParallelismConfig(),
                hf_assets_path=str(RELEASED),
                seq_len=4097,
            )

    def test_logits_gradients_and_round_trip_match_hf(self):
        variants = {
            "released": {},
            "mem_rope_and_attention_adapters": {
                "use_mem_rope": True,
                "use_shared_attention_adapter": True,
            },
            "one_block_two_groups_no_conv_bias": {
                "num_mem_blocks": 1,
                "mamba_ngroups": 2,
                "use_conv_bias": False,
            },
        }
        for name, overrides in variants.items():
            with self.subTest(name):
                self._check(_tiny(**overrides))

    def _check(self, cfg_dict):
        hf, model, adapter = _pair(cfg_dict)
        # Token 0 is the pad token, whose embedding row gets no lookup gradient.
        ids = torch.randint(0, VOCAB, (SEQ,))
        ids[3] = 0
        positions = torch.arange(SEQ)
        ref = hf(input_ids=ids[None], use_cache=False).logits[0]
        with torch.no_grad():
            out = _ours(model, ids, positions)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

        weight = torch.randn_like(ref)
        (ref * weight).sum().backward()
        _use_causal_attention(model)
        ours = _ours_causal(model, ids, positions)
        torch.testing.assert_close(ours, ref, rtol=1e-4, atol=1e-5)
        (ours * weight).sum().backward()
        grads = adapter.to_hf({n: p.grad for n, p in model.named_parameters()})
        for name, p in hf.named_parameters():
            torch.testing.assert_close(
                grads[name], p.grad, rtol=1e-4, atol=1e-5, msg=name
            )

        # The export has exactly the tensors an HF checkpoint has.
        with tempfile.TemporaryDirectory() as tmp:
            hf.save_pretrained(tmp)
            with safe_open(Path(tmp) / "model.safetensors", "pt") as f:
                saved = {name: f.get_tensor(name) for name in f.keys()}
        state = dict(model.state_dict())
        back = adapter.to_hf(state)
        self.assertEqual(set(back), set(saved))
        for name, value in back.items():
            torch.testing.assert_close(value, saved[name], rtol=0, atol=0, msg=name)
        # And the checkpoint's names alone load every weight.
        again = adapter.from_hf(saved)
        self.assertEqual(set(again), set(state))
        for name, value in again.items():
            torch.testing.assert_close(value, state[name], rtol=0, atol=0, msg=name)

    def test_packed_documents_equal_each_alone(self):
        hf, model, _ = _pair(_tiny())
        # Boundaries inside a chunk, on a chunk edge, a document spanning several
        # chunks, and documents shorter than the conv kernel.
        lengths = (5, 3, 20, 1, 2, 9)
        ids = torch.randint(1, VOCAB, (sum(lengths),))
        positions = torch.cat([torch.arange(n) for n in lengths])
        with torch.no_grad():
            packed = _ours(model, ids, positions).split(lengths)
            for tokens, got in zip(ids.split(lengths), packed, strict=True):
                alone = hf(input_ids=tokens[None], use_cache=False).logits[0]
                torch.testing.assert_close(got, alone, rtol=1e-4, atol=1e-5)

    def test_activation_remat_keeps_gradients(self):
        overrides = {
            "plain": {},
            "attention_adapters": {
                "use_shared_attention_adapter": True,
                "use_mem_rope": True,
            },
        }
        for policy in (DefaultActivationRematConfig, FullActivationRematConfig):
            for name, override in overrides.items():
                with self.subTest(policy.__name__, variant=name):
                    _, model, _ = _pair(_tiny(**override))
                    _use_causal_attention(model)
                    ids = torch.randint(1, VOCAB, (SEQ,))
                    positions = torch.arange(SEQ)
                    _ours_causal(model, ids, positions).sum().backward()
                    expected = {n: p.grad for n, p in model.named_parameters()}
                    model.zero_grad(set_to_none=True)
                    policy().apply(model)
                    _ours_causal(model, ids, positions).sum().backward()
                    for n, p in model.named_parameters():
                        torch.testing.assert_close(
                            p.grad, expected[n], rtol=0, atol=0, msg=n
                        )

    def test_flops_count_every_use_of_a_shared_block(self):
        cfg = make_model_config(_tiny(), seq_len=SEQ, parallelism=ParallelismConfig())
        model = cfg.build()
        model.init_states()
        estimate = cfg.build_flops_estimator(model, seq_len=SEQ)
        positions = torch.arange(SEQ)
        batch = {
            "positions": positions,
            "padding_mask": torch.zeros(SEQ, dtype=torch.bool),
        }
        attention = sum(
            count * block.attention.flops(positions)
            for count, block in zip((3, 2), cfg.shared_blocks, strict=True)
        )
        self.assertGreater(estimate(batch), attention)


if __name__ == "__main__":
    unittest.main()
