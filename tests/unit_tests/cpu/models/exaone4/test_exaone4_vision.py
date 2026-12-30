# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EXAONE 4.5 and HyperCLOVA X 32B vision: tiny random HF models vs ours.

The flash varlen kernel has no CPU implementation, so it is replaced by SDPA
over each segment; everything around it is the real code.
"""

import tempfile
import unittest
from unittest import mock

import torch
import torch.nn.functional as F
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import DeterministicVarlenInnerAttention
from torchtitan.models.exaone4 import build_model_config as build_exaone
from torchtitan.models.hyperclovax import build_model_config as build_hcx
from transformers import (
    Exaone4_5_Config,
    Exaone4_5_ForConditionalGeneration,
    HyperCLOVAXConfig,
    HyperCLOVAXVisionV2Config,
    HyperCLOVAXVisionV2ForConditionalGeneration,
)

VOCAB, IMAGE_ID, VIDEO_ID = 128, 5, 6
# One image and a two-frame video; 3x3 merge windows do not divide them evenly.
IMAGE_GRID, VIDEO_GRID = (1, 8, 12), (2, 4, 4)

_TEXT = dict(
    vocab_size=VOCAB,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=128,
    pad_token_id=0,
)
_VISION = dict(
    depth=3,
    hidden_size=32,
    intermediate_size=48,
    num_heads=4,
    out_hidden_size=64,
    patch_size=14,
    temporal_patch_size=2,
    spatial_merge_size=2,
    window_size=84,
    fullatt_block_indexes=[1],
    hidden_act="silu",
)


def _sdpa_varlen(self, q, k, v, *, attention_metadata, scale=None):
    cu = attention_metadata.cu_seq_q.tolist()
    return torch.cat(
        [
            F.scaled_dot_product_attention(
                *(x[a:b].transpose(0, 1) for x in (q, k, v)),
                scale=scale,
                enable_gqa=k.shape[1] != q.shape[1],
            ).transpose(0, 1)
            for a, b in zip(cu[:-1], cu[1:])
        ]
    )


def _tiny_exaone():
    config = Exaone4_5_Config(
        text_config=dict(
            _TEXT,
            model_type="exaone4",
            sliding_window=16,
            layer_types=["sliding_attention", "full_attention"],
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
            tie_word_embeddings=False,
        ),
        vision_config=dict(_VISION, num_key_value_heads=2),
        image_token_id=IMAGE_ID,
        video_token_id=VIDEO_ID,
        attn_implementation="sdpa",
    )
    return Exaone4_5_ForConditionalGeneration(config)


def _tiny_hcx():
    text = HyperCLOVAXConfig(
        **_TEXT,
        eos_token_id=1,
        rope_parameters={"rope_type": "default", "rope_theta": 50000000.0},
        attention_multiplier=0.25,
        embedding_multiplier=1.0,
        residual_multiplier=1.0,
        logits_scaling=1.0,
        use_post_norm=False,
    )
    config = HyperCLOVAXVisionV2Config(
        text_config=text.to_dict(),
        vision_config=dict(_VISION, model_type="qwen2_5_vl_vision"),
        image_token_id=IMAGE_ID,
        video_token_id=VIDEO_ID,
        # The released checkpoint stores lm_head apart from the embedding.
        tie_word_embeddings=False,
        attn_implementation="sdpa",
    )
    return HyperCLOVAXVisionV2ForConditionalGeneration(config)


@mock.patch.object(DeterministicVarlenInnerAttention, "forward", _sdpa_varlen)
@mock.patch(
    "torchtitan.models.common.attention.attention.activate_cuda_flash_attention_impl",
    lambda: None,
)
class TestVision(unittest.TestCase):
    def setUp(self):
        # Compiled FlexAttention that generalizes over shapes seen by earlier
        # tests fails to build on CPU (undeclared cur_kvSplitSize).
        torch._dynamo.reset()

    def test_exaone_4_5(self):
        self._check(_tiny_exaone, build_exaone, "4.5-33B-VL", "model.visual.")

    def test_hyperclovax_32b(self):
        self._check(_tiny_hcx, build_hcx, "32B-VL", "model.vision_projector.")

    def _check(self, make_hf, build, flavor, tower_prefix):
        torch.manual_seed(0)
        hf = make_hf().float().eval()
        with torch.no_grad():
            for name, p in hf.named_parameters():
                if "norm" in name or "ln_q" in name:
                    p.uniform_(0.5, 1.5)
                else:
                    p.normal_(std=0.1)
        with tempfile.TemporaryDirectory() as tmp:
            hf.config.save_pretrained(tmp)
            cfg = build(flavor, parallelism=ParallelismConfig(), hf_assets_path=tmp)
        model = cfg.build()
        model.init_states()
        adapter = model.state_dict_adapter_cls(cfg, None)
        converted = adapter.from_hf(dict(hf.state_dict()))
        params = dict(model.named_parameters())
        self.assertEqual(sorted(converted), sorted(params))
        model.load_state_dict(converted, strict=False)
        self.assertEqual(
            sum(p.numel() for p in params.values()),
            sum(p.numel() for p in hf.parameters()),
        )

        merged = [t * h * w // 4 for t, h, w in (IMAGE_GRID, VIDEO_GRID)]
        ids = torch.randint(10, VOCAB, (64,))
        ids[3 : 3 + merged[0]] = IMAGE_ID
        ids[40 : 40 + merged[1]] = VIDEO_ID
        image, video = (
            torch.randn(t * h * w, 3 * 2 * 14 * 14)
            for t, h, w in (IMAGE_GRID, VIDEO_GRID)
        )
        grid, grid_video = (torch.tensor([g]) for g in (IMAGE_GRID, VIDEO_GRID))
        positions = torch.arange(len(ids))
        with torch.no_grad():
            ref = hf(
                input_ids=ids[None],
                pixel_values=image,
                image_grid_thw=grid,
                pixel_values_videos=video,
                video_grid_thw=grid_video,
                use_cache=False,
            ).logits[0]
            out = model.eval()(
                ids,
                pixel_values=image,
                grid_thw=grid,
                pixel_values_videos=video,
                grid_thw_videos=grid_video,
                special_tokens={"image_id": IMAGE_ID, "video_id": VIDEO_ID},
                positions=positions,
                attention_metadata=model._get_attention_metadata(positions),
            )
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

        # Export uses the released file names; HF's in-memory ones are read too.
        back = adapter.to_hf(dict(model.state_dict()))
        self.assertTrue(any(k.startswith(tower_prefix) for k in back))
        again = adapter.from_hf(back)
        self.assertEqual(sorted(again), sorted(converted))
        for name, value in converted.items():
            torch.testing.assert_close(again[name], value, rtol=0, atol=0)
        renamed = {
            k.replace("model.vision_projector.", "model.projector."): v
            for k, v in back.items()
        }
        self.assertEqual(sorted(renamed), sorted(hf.state_dict()))
        for name, value in hf.state_dict().items():
            torch.testing.assert_close(renamed[name], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
