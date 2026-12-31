# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Amazon Ergo: config.json handling, and a tiny random HF model vs ours."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.ergo import build_model_config, ErgoModel
from torchtitan.tools.utils import set_default_dtype
from torchtitan_recipes.models import ergo as recipes
from transformers import ErgoConfig, ErgoForCausalLM

SEQ, VOCAB, PAD, WINDOW = 24, 64, 0, 4


def _tiny_config(**kwargs) -> ErgoConfig:
    return ErgoConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        first_dense_intermediate_size=40,
        num_dense_blocks=1,
        moe_intermediate_size=16,
        shared_intermediate_size=24,
        num_experts=6,
        num_experts_per_tok=2,
        max_position_embeddings=SEQ,
        local_attention_window=WINDOW,
        global_attention_every_n_layers=2,
        rope_parameters={"rope_type": "default", "rope_theta": 1000.0},
        rms_norm_eps=1e-6,
        pad_token_id=PAD,
        tie_word_embeddings=False,
        **kwargs,
    )


def _save_tiny_hf(path: str, **kwargs) -> None:
    """A random HF model saved in the released checkpoint layout."""
    torch.manual_seed(0)
    hf = ErgoForCausalLM(_tiny_config(**kwargs))
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "residual_gate" in name:
                p.normal_(std=1.0)
            elif "norm" in name:
                p.uniform_(0.5, 1.5)
            else:
                p.normal_(std=0.2)
        hf.model.embed_tokens.weight[PAD].zero_()
        for layer in hf.model.layers[1:]:
            layer.mlp.gate.e_score_correction_bias.normal_(std=0.1)
    hf.save_pretrained(path)


def _released_state(path: str) -> dict[str, torch.Tensor]:
    state = {}
    for file in sorted(Path(path).glob("*.safetensors")):
        state.update(load_file(file))
    return state


def _build(path: str, attn_backend: str = "flex", **kwargs):
    return build_model_config(
        "55b",
        parallelism=kwargs.pop("parallelism", ParallelismConfig()),
        hf_assets_path=path,
        attn_backend=attn_backend,
        **kwargs,
    )


class _NaiveAttention(torch.nn.Module):
    """FlexAttention and varlen have no CPU backward."""

    def __init__(self, window: int | None):
        super().__init__()
        self.window = window

    def forward(self, q, k, v, *, scale, **kwargs):
        rep = q.shape[1] // k.shape[1]
        k, v = (x.repeat_interleave(rep, dim=1) for x in (k, v))
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1),
            k.transpose(0, 1),
            v.transpose(0, 1),
            attn_mask=self._visible(q.shape[0]),
            scale=scale,
        )
        return out.transpose(0, 1)

    def _visible(self, num_tokens: int) -> torch.Tensor:
        position = torch.arange(num_tokens)
        distance = position[:, None] - position[None, :]
        visible = distance >= 0
        if self.window is not None:
            visible &= distance < self.window
        return visible


def _ours(path: str, dtype: torch.dtype) -> tuple[ErgoModel, object]:
    cfg = _build(path)
    with set_default_dtype(dtype):
        with torch.device("meta"):
            model = cfg.build()
        model.to_empty(device="cpu")
        model.init_states(buffer_device=torch.device("cpu"))
    adapter = ErgoModel.state_dict_adapter_cls(cfg, path)
    released = {
        k: v.to(dtype) if v.dtype == torch.float32 and dtype == torch.float32 else v
        for k, v in _released_state(path).items()
    }
    model.load_state_dict(adapter.from_hf(released), strict=True)
    for layer, config in zip(model.layers.values(), cfg.layers):
        window = getattr(
            config.attention.inner_attention, "sliding_window_size", None
        )
        layer.attention.inner_attention = _NaiveAttention(window)
    return model, adapter


class TestErgo(unittest.TestCase):
    def _compare(self, dtype: torch.dtype, tol: float, **config):
        with tempfile.TemporaryDirectory() as tmp:
            _save_tiny_hf(tmp, **config)
            hf = ErgoForCausalLM.from_pretrained(
                tmp, dtype=dtype, attn_implementation="sdpa"
            )
            model, adapter = _ours(tmp, dtype)

        torch.manual_seed(1)
        tokens = torch.randint(1, VOCAB, (SEQ,))
        labels = torch.randint(1, VOCAB, (SEQ,))
        positions = torch.arange(SEQ)

        hf_logits = hf(tokens[None], use_cache=False).logits[0]
        F.cross_entropy(hf_logits.float(), labels).backward()
        logits = model(tokens, positions, model._get_attention_metadata(positions))
        F.cross_entropy(logits.float(), labels).backward()

        self.assertEqual(logits.dtype, torch.float32)
        torch.testing.assert_close(logits, hf_logits, rtol=tol, atol=tol)

        with tempfile.TemporaryDirectory() as tmp:
            # HF's own export of its gradients gives them in the released layout.
            with torch.no_grad():
                for p in hf.parameters():
                    p.copy_(p.grad)
                for hf_layer in hf.model.layers[1:]:
                    hf_layer.mlp.gate.e_score_correction_bias.zero_()
            hf.save_pretrained(tmp)
            hf_grads = _released_state(tmp)
        grads = adapter.to_hf(
            {name: p.grad for name, p in model.named_parameters()},
        )
        self.assertEqual(
            set(grads), {k for k in hf_grads if not k.endswith("router_bias")}
        )
        for key, grad in grads.items():
            scale = hf_grads[key].float().abs().max().item()
            torch.testing.assert_close(
                grad.float(),
                hf_grads[key].float(),
                rtol=0,
                atol=tol * max(scale, 1e-3),
                msg=lambda m, key=key: f"{key}: {m}",
            )

    def test_logits_and_gradients_match_hf_fp32(self):
        self._compare(torch.float32, 2e-5)

    def test_logits_and_gradients_match_hf_with_qk_scale(self):
        self._compare(torch.float32, 2e-5, global_attention_scale=3.0)

    def test_logits_and_gradients_match_hf_bf16(self):
        # bf16 weights with HF's fp32 modules. CPU matmul kernels round
        # differently between the grouped and the looped expert products.
        self._compare(torch.bfloat16, 3e-2)

    def test_fp32_parameters_in_a_bf16_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            _save_tiny_hf(tmp)
            model, _ = _ours(tmp, torch.bfloat16)
        fp32 = {n for n, p in model.named_parameters() if p.dtype == torch.float32}
        self.assertEqual(fp32, {n for n, _ in model.named_preserve_dtype_params()})
        for name in (
            "tok_embeddings.weight",
            "norm.weight",
            "layers.1.attention.q_norm.weight",
            "layers.1.attention_gate.weight",
            "layers.1.feed_forward.router.gate.weight",
            "layers.1.feed_forward.routed_experts.w2.norm_weight",
            "layers.1.feed_forward.shared_experts.norm.weight",
        ):
            self.assertIn(name, fp32)
        bf16 = model.layers["1"].feed_forward
        self.assertEqual(bf16.routed_experts.w13.weight.dtype, torch.bfloat16)
        self.assertEqual(model.lm_head.weight.dtype, torch.bfloat16)
        self.assertEqual(bf16.expert_bias_E.dtype, torch.float32)

    def test_round_trip_through_the_released_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            _save_tiny_hf(tmp)
            released = _released_state(tmp)
            model, adapter = _ours(tmp, torch.float32)
        exported = adapter.to_hf(model.state_dict())
        self.assertEqual(set(exported), set(released))
        for key, value in released.items():
            torch.testing.assert_close(exported[key], value.to(exported[key].dtype))

    def test_config_is_read_from_config_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            _save_tiny_hf(tmp)
            cfg = _build(tmp)
        self.assertEqual(
            [
                getattr(l.attention.inner_attention, "sliding_window_size", None)
                for l in cfg.layers
            ],
            [WINDOW, None, WINDOW, None],
        )
        self.assertEqual([l.attention.rope is None for l in cfg.layers], [0, 1, 0, 1])
        self.assertEqual(cfg.layers[0].feed_forward.up_proj.out_features, 40)
        moe = cfg.layers[1].feed_forward
        self.assertEqual(moe.num_experts, 6)
        self.assertEqual(moe.shared_experts.up_proj.out_features, 24)
        self.assertAlmostEqual(moe.router.route_scale, 8**0.5)
        self.assertTrue(moe.freeze_expert_bias)

    def test_recipes(self):
        with tempfile.TemporaryDirectory() as tmp:
            _save_tiny_hf(tmp)
            config = json.loads((Path(tmp) / "config.json").read_text())
            (Path(tmp) / "config.json").write_text(
                json.dumps(config | {"max_position_embeddings": 8192})
            )
            for build in (recipes.ergo_pretrain, recipes.ergo_cpt, recipes.ergo_sft):
                trainer = build(tmp, expert_parallel_degree=2)
                self.assertEqual(trainer.parallelism.expert_parallel_degree, 2)
                self.assertEqual(trainer.precision.dtype, "bfloat16")
                self.assertEqual(len(trainer.model.layers), 4)

    def test_unsupported_settings_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _save_tiny_hf(tmp)
            with self.assertRaisesRegex(NotImplementedError, "FSDP and expert"):
                _build(tmp, parallelism=ParallelismConfig(tensor_parallel_degree=2))
            path = Path(tmp) / "config.json"
            config = json.loads(path.read_text())
            path.write_text(json.dumps(config | {"moe_latent_size": 8}))
            with self.assertRaisesRegex(NotImplementedError, "moe_latent_size"):
                _build(tmp)


if __name__ == "__main__":
    unittest.main()
