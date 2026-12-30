# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Llama 4: tiny random HF models vs ours (FlexAttention), and the adapter round trip.

``configs/*/config.json`` are the released files.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.llama4 import (
    build_model_config,
    Llama4Model,
    Llama4MultimodalModel,
)
from torchtitan.models.llama4.model import ChunkedFlexInnerAttention
from torchtitan_recipes.models import llama4 as recipes
from transformers import (
    Llama4Config,
    Llama4ForConditionalGeneration,
    Llama4TextConfig,
    Llama4VisionConfig,
)

CONFIGS = Path(__file__).parent / "configs"
VOCAB, IMAGE_TOKEN, PAD = 128, 5, 0
# total_size of the released safetensors indexes, all bfloat16.
RELEASED_PARAMETERS = {"17B-16E": 217283587072 // 2, "17B-128E": 803167562752 // 2}


def _build(path, flavor="17B-16E", **kwargs):
    return build_model_config(
        flavor,
        parallelism=ParallelismConfig(),
        hf_assets_path=str(path),
        **kwargs,
    )


def _dense_attention(positions: torch.Tensor):
    """Stands in for flex_attention, which has no backward on CPU."""
    document = (positions == 0).cumsum(0)
    index = torch.arange(len(positions))
    causal = (document[:, None] == document[None]) & (index[:, None] >= index[None])

    def forward(self, q, k, v, *, attention_metadata, scale=None, enable_gqa=False):
        mask = causal
        if isinstance(self, ChunkedFlexInnerAttention):
            chunk = positions // self.chunk
            mask = mask & (chunk[:, None] == chunk[None])
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            k.transpose(0, 1)[None],
            v.transpose(0, 1)[None],
            attn_mask=mask,
            scale=scale,
            enable_gqa=enable_gqa,
        )
        return out[0].transpose(0, 1)

    return forward


class TestLlama4Config(unittest.TestCase):
    def test_released_sizes(self):
        for name, flavor in (
            ("Llama-4-Scout-17B-16E", "17B-16E"),
            ("Llama-4-Maverick-17B-128E", "17B-128E"),
        ):
            with self.subTest(name=name):
                cfg = _build(CONFIGS / name, flavor, enable_vision=True)
                self.assertEqual(len(cfg.layers), 48)
                self.assertEqual(cfg.max_context_length, 262144)
                self.assertEqual(
                    [layer.attention.rope is not None for layer in cfg.layers],
                    [True, True, True, False] * 12,
                )
                # RoPE layers attend in chunks, NoPE layers over everything.
                self.assertEqual(cfg.layers[0].attention.inner_attention.chunk_size, 8192)
                self.assertTrue(cfg.layers[3].attention.inner_attention.is_full_attention)
                scout = flavor == "17B-16E"
                self.assertEqual(
                    cfg.layers[0].attention.qk_norm_eps, 1e-5 if scout else None
                )
                self.assertEqual(cfg.layers[0].attention.rope.scaling is None, not scout)
                self.assertEqual(
                    [hasattr(layer.feed_forward, "router") for layer in cfg.layers],
                    [True] * 48 if scout else [False, True] * 24,
                )
                with torch.device("meta"):
                    model = cfg.build()
                # The released safetensors index's total_parameters.
                self.assertEqual(
                    sum(p.numel() for p in model.parameters()),
                    RELEASED_PARAMETERS[flavor],
                )

    def test_wrong_flavor_or_missing_assets_raise(self):
        with self.assertRaisesRegex(ValueError, "experts"):
            _build(CONFIGS / "Llama-4-Scout-17B-16E", "17B-128E")
        with self.assertRaisesRegex(ValueError, "hf_assets_path"):
            build_model_config("17B-16E", parallelism=ParallelismConfig())


class TestLlama4Recipes(unittest.TestCase):
    def test_recipes_build(self):
        path = str(CONFIGS / "Llama-4-Scout-17B-16E")
        for name in ("pretrain", "cpt", "sft", "lora"):
            with self.subTest(name=name):
                config = getattr(recipes, f"llama4_scout_{name}")(path)
                self.assertIsInstance(config.model, Llama4Model.Config)
                self.assertNotIsInstance(config.model, Llama4MultimodalModel.Config)
                self.assertEqual(config.checkpointer.initial_load_in_hf, name != "pretrain")
        router = recipes.llama4_scout_pretrain(path).model.layers[0].feed_forward.router
        self.assertEqual(router.aux_loss.coeff, 1e-3)


class TestLlama4AgainstHF(unittest.TestCase):
    def _run(
        self,
        *,
        flavor: str = "17B-16E",
        documents: tuple[int, ...] = (40,),
        images: bool = False,
    ):
        torch.manual_seed(0)
        maverick = flavor == "17B-128E"
        num_experts = 128 if maverick else 16
        text = Llama4TextConfig(
            vocab_size=VOCAB,
            hidden_size=64,
            intermediate_size=48,
            intermediate_size_mlp=80,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=16,
            num_local_experts=num_experts,
            interleave_moe_layer_step=2 if maverick else 1,
            use_qk_norm=not maverick,
            rope_parameters={"rope_type": "default", "rope_theta": 500000.0}
            if maverick
            else {
                "rope_type": "llama3",
                "rope_theta": 500000.0,
                "factor": 16.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 16,
            },
            max_position_embeddings=64,
            # Small enough that documents cross chunk and temperature steps.
            attention_chunk_size=7,
            floor_scale=5,
            attn_scale=0.3,
            pad_token_id=PAD,
        )
        vision = Llama4VisionConfig(
            hidden_size=32,
            # HF needs the MLP width to be the pixel-shuffled width, 4 * 32.
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            image_size=56,
            patch_size=14,
            vision_output_dim=24,
            projector_input_dim=24,
            projector_output_dim=24,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )
        config = Llama4Config(
            text_config=text,
            vision_config=vision,
            image_token_index=IMAGE_TOKEN,
            attn_implementation="sdpa",
        )
        hf = Llama4ForConditionalGeneration(config).float().eval()
        # HF leaves experts uninitialized or zero; ones-initialized norms and zero
        # biases would hide mapping mistakes.
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if "layernorm" in name or name.endswith("norm.weight"):
                    p.uniform_(0.5, 1.5)
                elif "router" in name:
                    p.normal_(std=0.3)
                else:
                    p.normal_(std=0.1)
            hf.language_model.model.embed_tokens.weight[PAD].zero_()

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        hf.save_pretrained(tmp.name)
        released = load_file(str(Path(tmp.name) / "model.safetensors"))

        cfg = _build(tmp.name, flavor, enable_vision=images)
        cls = Llama4MultimodalModel if images else Llama4Model
        adapter = cls.state_dict_adapter_cls(cfg, tmp.name)
        model = cfg.build()
        model.init_states()

        # The trainer's HF load: read our destination keys, then convert.
        destination = adapter.to_hf(dict(model.state_dict()))
        dcp.load(destination, storage_reader=adapter.get_hf_storage_reader(tmp.name))
        state = adapter.from_hf(destination)
        self.assertEqual(sorted(state), sorted(model.state_dict()))
        model.load_state_dict(state)

        # Exact round trip to the released tensors. An export of the text model
        # copies the vision weights from the source.
        back = adapter.to_hf_export(dict(model.state_dict()))
        self.assertEqual(sorted(back), sorted(released))
        for name, value in released.items():
            self.assertTrue(torch.equal(back[name], value), name)

        seq = sum(documents)
        positions = torch.cat([torch.arange(n) for n in documents])
        ids = torch.randint(10, VOCAB, (seq,))
        ids[1] = PAD
        labels = torch.randint(10, VOCAB, (seq,))
        pixels = None
        if images:
            # 56px / 14px = 4x4 patches, shuffled to 4 tokens a tile; two tiles
            # in the first document and one in the last.
            pixels = torch.randn(3, 3, 56, 56)
            ids[2:10] = IMAGE_TOKEN
            ids[seq - 6 : seq - 2] = IMAGE_TOKEN

        # HF sees each packed document on its own.
        refs, start, tile = [], 0, 0
        for length in documents:
            doc = ids[start : start + length]
            tiles = int((doc == IMAGE_TOKEN).sum()) // 4
            refs.append(
                hf(
                    input_ids=doc[None],
                    pixel_values=pixels[tile : tile + tiles] if tiles else None,
                    use_cache=False,
                ).logits[0]
            )
            start, tile = start + length, tile + tiles
        ref = torch.cat(refs)

        metadata = model._get_attention_metadata(positions)
        kwargs = {"pixel_values": pixels} if images else {}
        # FlexAttention itself, with its block masks.
        with torch.no_grad():
            out = model(ids, positions, metadata, **kwargs)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=2e-5)

        # FlexAttention has no backward on CPU; dense SDPA stands in for it.
        ChunkedFlexInnerAttention.chunk = 7
        self.addCleanup(delattr, ChunkedFlexInnerAttention, "chunk")
        with mock.patch.object(
            FlexInnerAttention, "forward", _dense_attention(positions)
        ):
            out = model(ids, positions, metadata, **kwargs)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=2e-5)

        torch.nn.functional.cross_entropy(ref, labels).backward()
        torch.nn.functional.cross_entropy(out, labels).backward()
        hf_grads = {
            n: torch.zeros_like(p) if p.grad is None else p.grad
            for n, p in hf.named_parameters()
            if images or n.startswith("language_model.")
        }
        grads = adapter.to_hf(
            {
                n: torch.zeros_like(p) if p.grad is None else p.grad
                for n, p in model.named_parameters()
            }
        )
        self.assertEqual(sorted(grads), sorted(hf_grads))
        for name, value in hf_grads.items():
            torch.testing.assert_close(
                grads[name], value, rtol=2e-4, atol=2e-5, msg=name
            )

    def test_scout(self):
        self._run()

    def test_scout_packed_documents(self):
        self._run(documents=(17, 23))

    def test_maverick_layout(self):
        self._run(flavor="17B-128E", documents=(17, 23))

    def test_images(self):
        self._run(images=True, documents=(17, 23))


class TestLlama4VarlenChunks(unittest.TestCase):
    def test_chunk_offsets(self):
        positions = torch.cat([torch.arange(10), torch.arange(5)])
        cfg = _build(CONFIGS / "Llama-4-Scout-17B-16E", attn_backend="varlen")
        chunked = cfg.layers[0].attention.inner_attention
        chunked.chunk_size = 4
        metadata = chunked.build_attention_metadata(positions)
        self.assertEqual(metadata.cu_seq_q.tolist(), [0, 4, 8, 10, 14, 15])


if __name__ == "__main__":
    unittest.main()
