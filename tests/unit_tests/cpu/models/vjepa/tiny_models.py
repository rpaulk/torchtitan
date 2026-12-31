# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tiny V-JEPA 2 models and inputs, and the reference-code comparison.

The reference is a facebookresearch/vjepa2 checkout named by ``VJEPA2_SRC``.
"""

import os
import sys
import types
from functools import partial

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torchtitan.models.vjepa.convert import from_meta
from torchtitan.models.vjepa.flavors import vit_large_config
from torchtitan.models.vjepa.loss import VJepaLoss
from torchtitan.models.vjepa.model import gather_patches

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


def tiny_model(**overrides):
    torch.manual_seed(0)
    model = vit_large_config(**{**TINY, **overrides}).build()
    model.init_states()
    return model


def clips_batch(batch=2):
    return torch.randn(batch, 3, 4, 32, 32, generator=torch.Generator().manual_seed(1))


def mask_pair():
    order = torch.stack(
        [
            torch.randperm(NUM_PATCHES, generator=torch.Generator().manual_seed(s))
            for s in (2, 3)
        ]
    )
    return order[:, :12].sort(dim=1).values, order[:, 12:20].sort(dim=1).values


def write_videos(path, num=2):
    rng = np.random.default_rng(0)
    for i in range(num):
        np.save(path / f"v{i}.npy", rng.integers(0, 255, (9, 40, 48, 3), np.uint8))


def import_reference():
    """The reference's model and mask classes; skips without ``VJEPA2_SRC``."""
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


def check_forward_matches_reference(reference, compute_dtype):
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
    model = tiny_model(compute_dtype=compute_dtype).to(device)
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

    clips = clips_batch().to(device)
    context_ids, target_ids = (ids.to(device) for ids in mask_pair())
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
