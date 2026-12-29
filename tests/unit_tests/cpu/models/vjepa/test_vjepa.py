# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests on tiny models. All run on CPU except the trainer one, which needs a GPU.

The tests against the reference code need ``VJEPA2_SRC`` to point to a
facebookresearch/vjepa2 checkout and are skipped without it.
"""

import os
import subprocess
import sys
import types
from functools import partial

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from torchtitan.models.vjepa.convert import from_hf, from_meta
from torchtitan.models.vjepa.data import transform_clip, VJepaDataLoader
from torchtitan.models.vjepa.loss import VJepaLoss
from torchtitan.models.vjepa.masks import MaskConfig, sample_masks
from torchtitan.models.vjepa.flavors import vit_large_config
from torchtitan.models.vjepa.model import gather_patches
from torchtitan_recipes.models.vjepa import vjepa2_vitl_continued
from torchtitan.models.vjepa.trainer import _warmup_cosine

TINY = dict(
    img_size=32,
    patch_size=8,
    num_frames=4,
    embed_dim=48,
    depth=2,
    num_heads=4,
    pred_embed_dim=24,
    pred_depth=2,
    pred_num_heads=2,
    num_mask_tokens=3,
    compute_dtype="float32",
)
NUM_PATCHES = 2 * 4 * 4
CLOSE = dict(rtol=1e-4, atol=1e-5)


def _tiny_model(**overrides):
    torch.manual_seed(0)
    model = vit_large_config(**{**TINY, **overrides}).build()
    model.init_states()
    return model


def _clips(batch=2):
    return torch.randn(batch, 3, 4, 32, 32, generator=torch.Generator().manual_seed(1))


def _masks():
    order = torch.stack(
        [
            torch.randperm(NUM_PATCHES, generator=torch.Generator().manual_seed(s))
            for s in (2, 3)
        ]
    )
    return order[:, :12].sort(dim=1).values, order[:, 12:20].sort(dim=1).values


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
    model = _tiny_model()
    model.load_state_dict(from_hf(hf.state_dict()), strict=True)
    return hf, model


def test_full_encoder_matches_hf(hf_pair):
    hf, model = hf_pair
    clips = _clips()
    with torch.no_grad():
        expected = hf.encoder(clips.transpose(1, 2)).last_hidden_state
        torch.testing.assert_close(model.encoder(clips), expected, **CLOSE)


def test_masked_encoder_matches_hf_layers_on_visible_patches(hf_pair):
    hf, model = hf_pair
    clips = _clips()
    ids, _ = _masks()
    with torch.no_grad():
        x = gather_patches(hf.encoder.embeddings(clips.transpose(1, 2)), ids)
        for layer in hf.encoder.layer:
            x = layer(x, ids)[0]
        expected = hf.encoder.layernorm(x)
        torch.testing.assert_close(model.encoder(clips, ids), expected, **CLOSE)


def test_predictor_matches_hf(hf_pair):
    hf, model = hf_pair
    context_ids, target_ids = _masks()
    full = torch.randn(2, NUM_PATCHES, 48)
    with torch.no_grad():
        # HF takes all encoder outputs and masks them itself, with mask token 1.
        expected = hf.predictor(full, [context_ids], [target_ids]).last_hidden_state
        actual = model.predictor(
            gather_patches(full, context_ids), context_ids, target_ids, mask_index=1
        )
    torch.testing.assert_close(actual, expected, **CLOSE)


def test_context_encoder_never_sees_masked_patches():
    model = _tiny_model()
    clips = _clips(batch=1)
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
    model = _tiny_model()
    clips = _clips()
    context_ids, target_ids = _masks()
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
    model = _tiny_model()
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
    lr = partial(
        _warmup_cosine, warmup_steps=10, total_steps=20, start=0.2, final=1.0
    )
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


def _write_videos(path, num=2):
    rng = np.random.default_rng(0)
    for i in range(num):
        np.save(path / f"v{i}.npy", rng.integers(0, 255, (9, 40, 48, 3), np.uint8))


def test_dataloader_resumes(tmp_path):
    _write_videos(tmp_path)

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
    source = os.environ.get("VJEPA2_SRC")
    if not source:
        pytest.skip("VJEPA2_SRC is not set")
    sys.path.insert(0, source)
    if "timm" not in sys.modules:
        # The reference imports drop_path only, and never calls it at rate 0.
        for name in ("timm", "timm.models", "timm.models.layers"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["timm.models.layers"].drop_path = None
    from src.masks import multiseq_multiblock3d
    from src.models import predictor, vision_transformer

    return types.SimpleNamespace(
        encoder=vision_transformer.VisionTransformer,
        predictor=predictor.vit_predictor,
        masks=multiseq_multiblock3d._MaskGenerator,
    )


# bfloat16 needs a GPU: CPU autocast has other dtype rules than CUDA's, which
# decide the precision of the RoPE angles.
@pytest.mark.parametrize(
    "compute_dtype",
    [
        "float32",
        pytest.param(
            "bfloat16",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="needs one GPU"
            ),
        ),
    ],
)
def test_forward_matches_reference(reference, compute_dtype):
    """Loss and gradients against the reference modules, teacher included."""
    device = "cpu" if compute_dtype == "float32" else "cuda"
    autocast = partial(
        torch.autocast,
        device,
        dtype=torch.bfloat16,
        enabled=compute_dtype == "bfloat16",
    )
    torch.manual_seed(0)
    norm = partial(torch.nn.LayerNorm, eps=1e-6)
    encoder, teacher = (
        reference.encoder(
            img_size=32,
            patch_size=8,
            num_frames=4,
            embed_dim=48,
            depth=2,
            num_heads=4,
            norm_layer=norm,
            use_rope=True,
        )
        for _ in range(2)
    )
    predictor = reference.predictor(
        img_size=32,
        patch_size=8,
        num_frames=4,
        embed_dim=48,
        predictor_embed_dim=24,
        depth=2,
        num_heads=2,
        use_rope=True,
        use_mask_tokens=True,
        num_mask_tokens=3,
        zero_init_mask_tokens=False,
    )

    def state(module):
        return {f"module.backbone.{k}": v for k, v in module.state_dict().items()}

    for module in (encoder, teacher, predictor):
        module.to(device)
    model = _tiny_model(compute_dtype=compute_dtype).to(device)
    model.load_state_dict(
        from_meta(
            {
                "encoder": state(encoder),
                "predictor": state(predictor),
                "target_encoder": state(teacher),
            }
        ),
        strict=True,
    )

    clips = _clips().to(device)
    context_ids, target_ids = (ids.to(device) for ids in _masks())
    with autocast():
        with torch.no_grad():
            target = F.layer_norm(teacher(clips), (48,))
        z = predictor(
            encoder(clips, masks=context_ids), context_ids, target_ids, mask_index=0
        )
        expected = torch.mean(torch.abs(z - gather_patches(target, target_ids)))
    expected.backward()

    out = model(clips, [context_ids], [target_ids])
    loss, _ = VJepaLoss.Config().build()(out)
    loss.backward()
    # The same ops on the same device: tight in bfloat16 too.
    torch.testing.assert_close(loss, expected, **CLOSE)
    grads = from_meta(
        {
            "encoder": {k: p.grad for k, p in encoder.named_parameters()},
            "predictor": {
                k: p.grad if p.grad is not None else torch.zeros_like(p)
                for k, p in predictor.named_parameters()
            },
            "target_encoder": {},
        }
    )
    params = dict(model.named_parameters())
    for name, grad in grads.items():
        torch.testing.assert_close(params[name].grad, grad, msg=name, **CLOSE)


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


_TRAIN = """
import sys, torch
from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.models.vjepa.data import VJepaDataLoader
from torchtitan.models.vjepa.masks import MaskConfig
from torchtitan.models.vjepa.flavors import vit_large_config
from torchtitan_recipes.models.vjepa import vjepa2_vitl_continued

data_dir, out_dir, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
config = vjepa2_vitl_continued()
config.model = vit_large_config(**{tiny})
config.hf_assets_path = data_dir
config.dump_folder = out_dir
config.dataloader = VJepaDataLoader.Config(
    data_dir=data_dir, num_frames=4, crop_size=32, patch_size=8, num_workers=1,
    masks=[MaskConfig(num_blocks=2, spatial_scale=(0.2, 0.2))],
)
config.training.num_tokens_per_microbatch_per_dp_rank = 2 * 32
config.training.steps = steps
config.metrics.log_freq = 1
config.checkpointer = CheckpointManager.Config(interval=2, last_save_model_only=False)
config.ema_momentum = (0.5, 0.5)
config.debug.deterministic = True
config.__post_init__()
trainer = config.build()
trainer.train()
model = trainer.engine.model_parts[0]
state = {{k: getattr(v, "full_tensor", lambda v=v: v)() for k, v in model.state_dict().items()}}
torch.save(state, f"{{out_dir}}/state{{steps}}.pt")
trainer.close()
torch.distributed.destroy_process_group()
"""


def test_recipe_rejects_low_precision_teacher():
    config = vjepa2_vitl_continued()
    config.precision.param_dtype = "bfloat16"
    with pytest.raises(ValueError, match="param_dtype"):
        config.__post_init__()


# The trainer needs an accelerator: torchtitan falls back to "cuda" without one.
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs one GPU")
def test_trainer_updates_teacher_and_resumes(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write_videos(data)
    script = tmp_path / "train.py"
    script.write_text(_TRAIN.format(tiny=TINY))

    def run(out, steps):
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=1",
            str(script),
            str(data),
            str(tmp_path / out),
            str(steps),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr[-4000:]
        return torch.load(tmp_path / out / f"state{steps}.pt", weights_only=True)

    straight = run("straight", 4)
    run("resumed", 2)
    resumed = run("resumed", 4)  # loads step 2
    for name, value in straight.items():
        torch.testing.assert_close(resumed[name], value, msg=name, rtol=0, atol=0)
    name = "layers.0.attention.qkv.weight"
    assert not torch.equal(straight[f"target_encoder.{name}"], straight[f"encoder.{name}"])
