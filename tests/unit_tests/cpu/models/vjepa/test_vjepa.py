# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests on tiny models.

The tests against the reference code need ``VJEPA2_SRC`` to point to a
facebookresearch/vjepa2 checkout and are skipped without it.
"""

from functools import partial

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    DefaultActivationRematConfig,
)
from torchtitan.models.vjepa.convert import from_hf
from torchtitan.models.vjepa.data import transform_clip, VJepaDataLoader
from torchtitan.models.vjepa.loss import VJepaLoss
from torchtitan.models.vjepa.masks import MaskConfig, sample_masks
from torchtitan.models.vjepa.model import gather_patches
from torchtitan.models.vjepa.trainer import warmup_cosine
from torchtitan_recipes.models.vjepa import vjepa2_vitl_continued

from tests.unit_tests.cpu.models.vjepa.tiny_models import (
    check_forward_matches_reference,
    clips_batch,
    CLOSE,
    import_reference,
    mask_pair,
    NUM_PATCHES,
    tiny_model,
    write_videos,
)


@pytest.fixture(scope="module")
def hf_pair():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.VJEPA2Config(
        crop_size=32,
        patch_size=8,
        frames_per_clip=4,
        hidden_size=48,
        num_attention_heads=4,
        num_hidden_layers=2,
        pred_hidden_size=24,
        pred_num_attention_heads=2,
        pred_num_hidden_layers=2,
        pred_num_mask_tokens=3,
        attn_implementation="sdpa",
    )
    hf = transformers.VJEPA2Model(config).eval()
    with torch.no_grad():
        # The HF default leaves the mask tokens at zero.
        hf.predictor.embeddings.mask_tokens.normal_(std=0.02)
    model = tiny_model()
    model.load_state_dict(from_hf(hf.state_dict()), strict=True)
    return hf, model


def test_full_encoder_matches_hf(hf_pair):
    hf, model = hf_pair
    clips = clips_batch()
    with torch.no_grad():
        expected = hf.encoder(clips.transpose(1, 2)).last_hidden_state
        torch.testing.assert_close(model.encoder(clips), expected, **CLOSE)


def test_masked_encoder_matches_hf_layers_on_visible_patches(hf_pair):
    hf, model = hf_pair
    clips = clips_batch()
    ids, _ = mask_pair()
    with torch.no_grad():
        x = gather_patches(hf.encoder.embeddings(clips.transpose(1, 2)), ids)
        for layer in hf.encoder.layer:
            x = layer(x, ids)[0]
        expected = hf.encoder.layernorm(x)
        torch.testing.assert_close(model.encoder(clips, ids), expected, **CLOSE)


def test_predictor_matches_hf(hf_pair):
    hf, model = hf_pair
    context_ids, target_ids = mask_pair()
    full = torch.randn(2, NUM_PATCHES, 48)
    with torch.no_grad():
        # HF takes all encoder outputs and masks them itself, with mask token 1.
        expected = hf.predictor(full, [context_ids], [target_ids]).last_hidden_state
        actual = model.predictor(
            gather_patches(full, context_ids), context_ids, target_ids, mask_index=1
        )
    torch.testing.assert_close(actual, expected, **CLOSE)


def test_context_encoder_never_sees_masked_patches():
    model = tiny_model()
    clips = clips_batch(batch=1)
    context_ids = torch.arange(16)[None]  # the first tubelet
    changed = clips.clone()
    changed[:, :, 2:] += 1.0  # pixels of the second tubelet only
    with torch.no_grad():
        torch.testing.assert_close(
            model.encoder(changed, context_ids), model.encoder(clips, context_ids)
        )
        # Masking after a full forward would leak.
        assert not torch.allclose(
            model.encoder(changed)[:, :16], model.encoder(clips)[:, :16]
        )


def test_forward_and_loss():
    model = tiny_model()
    clips = clips_batch()
    context_ids, target_ids = mask_pair()
    out = model(clips, [context_ids, context_ids], [target_ids, target_ids])
    with torch.no_grad():
        full = F.layer_norm(model.target_encoder(clips), (48,))
    torch.testing.assert_close(out.targets[0], gather_patches(full, target_ids))
    assert not out.targets[0].requires_grad

    loss, metrics = VJepaLoss.Config().build()(
        out, global_loss_token_counts=torch.tensor(8)
    )
    expected = torch.mean(torch.abs(out.preds[0] - out.targets[0]))
    # Both masks are equal, and this rank holds 2 of the 8 clips.
    torch.testing.assert_close(loss, expected * 2 / 8)
    assert set(metrics) == {
        "vjepa/pred_std_mean",
        "vjepa/target_std_mean",
        "vjepa/context_std_mean",
    }
    loss.backward()
    assert all(p.grad is None for p in model.target_encoder.parameters())
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert all(p.grad is not None for p in trainable)


def test_teacher_starts_equal_and_moves_by_momentum():
    model = tiny_model()
    for t, s in zip(model.target_encoder.parameters(), model.encoder.parameters()):
        assert torch.equal(t, s) and not t.requires_grad
    before = [p.clone() for p in model.target_encoder.parameters()]
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.add_(1.0)
    model.update_teacher(0.75)
    for t, old, s in zip(
        model.target_encoder.parameters(), before, model.encoder.parameters()
    ):
        torch.testing.assert_close(t, 0.75 * old + 0.25 * s)


def test_masks_are_complementary_and_reproducible():
    config = MaskConfig(num_blocks=2, spatial_scale=(0.2, 0.2))
    kwargs = dict(batch_size=3, duration=4, height=8, width=8, iteration=5)
    enc, pred = sample_masks(
        config, generator=torch.Generator().manual_seed(0), **kwargs
    )
    again = sample_masks(config, generator=torch.Generator().manual_seed(0), **kwargs)
    assert torch.equal(enc, again[0]) and torch.equal(pred, again[1])
    for e, p in zip(enc, pred):
        assert not set(e.tolist()) & set(p.tolist())
        # Blocks span all frames (temporal scale 1), so each frame has the same mask.
        assert torch.equal(e % 64, (e % 64)[: len(e) // 4].repeat(4))


def test_warmup_schedule():
    lr = partial(warmup_cosine, warmup_steps=10, total_steps=20, start=0.2, final=1.0)
    assert lr(0) == pytest.approx(0.28)  # the reference's first step
    assert lr(9) == pytest.approx(1.0)
    assert lr(19) == pytest.approx(1.0)


def test_crop_and_normalization():
    frames = np.full((4, 40, 60, 3), 128, dtype=np.uint8)
    clip = transform_clip(
        frames,
        np.random.default_rng(0),
        size=32,
        scale=(0.3, 1.0),
        ratio=(0.75, 1.35),
        flip=True,
    )
    assert clip.shape == (3, 4, 32, 32)
    expected = (128 / 255 - 0.485) / 0.229
    torch.testing.assert_close(clip[0], torch.full((4, 32, 32), expected))


def test_dataloader_resumes(tmp_path):
    write_videos(tmp_path)

    def build():
        return VJepaDataLoader.Config(
            data_dir=str(tmp_path),
            num_frames=4,
            crop_size=32,
            patch_size=8,
            masks=[MaskConfig(num_blocks=2, spatial_scale=(0.2, 0.2))],
            num_workers=2,
        ).build(
            dp_world_size=1,
            dp_rank=0,
            max_context_length=NUM_PATCHES,
            num_tokens_per_microbatch=2 * NUM_PATCHES,
        )

    first = build()
    iterator = iter(first)
    batches = [next(iterator) for _ in range(3)]
    iterator.close()
    assert batches[0].input.shape == (2, 3, 4, 32, 32)
    assert not torch.equal(batches[0].input, batches[1].input)

    resumed = build()
    resumed.load_state_dict({"dp_rank_0": {"step": 2}})
    iterator = iter(resumed)
    third = next(iterator)
    iterator.close()
    assert torch.equal(third.input, batches[2].input)
    assert torch.equal(third.masks_enc[0], batches[2].masks_enc[0])


@pytest.fixture(scope="module")
def reference():
    return import_reference()


def test_forward_matches_reference(reference):
    """Loss and gradients against the reference modules, teacher included."""
    check_forward_matches_reference(reference, "float32")


@pytest.mark.parametrize("batch_size", [1, 4])
def test_masks_match_reference(reference, batch_size):
    kwargs = dict(
        crop_size=256,
        num_frames=16,
        spatial_patch_size=16,
        temporal_patch_size=2,
        spatial_pred_mask_scale=(0.15, 0.15),
        temporal_pred_mask_scale=(1.0, 1.0),
        aspect_ratio=(0.75, 1.5),
        npred=8,
    )
    generator = reference.masks(**kwargs)
    config = MaskConfig(num_blocks=8, spatial_scale=(0.15, 0.15))
    for iteration in range(3):
        torch.manual_seed(iteration)
        expected = generator(batch_size)
        torch.manual_seed(iteration)
        actual = sample_masks(
            config,
            batch_size=batch_size,
            duration=8,
            height=16,
            width=16,
            iteration=iteration,
        )
        assert torch.equal(actual[0], expected[0].view(batch_size, -1))
        assert torch.equal(actual[1], expected[1].view(batch_size, -1))


def test_recipe_rejects_low_precision_teacher():
    config = vjepa2_vitl_continued()
    config.precision.param_dtype = "bfloat16"
    with pytest.raises(ValueError, match="param_dtype"):
        config.__post_init__()


@pytest.mark.parametrize(
    "remat",
    [
        ActivationRematConfig(save_regions=["*"]),
        DefaultActivationRematConfig(offload_regions=["*"]),
    ],
)
def test_recipe_rejects_unimplemented_remat(remat):
    config = vjepa2_vitl_continued()
    config.activation_remat = remat
    with pytest.raises(ValueError, match="activation_remat"):
        config.__post_init__()
