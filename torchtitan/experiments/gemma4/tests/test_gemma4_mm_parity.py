# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Vision/audio modules vs transformers: same weights and inputs -> same outputs and gradients.

``tiny`` cases use random weights (CPU fp32, no downloads). ``real`` cases use the released weights under
$GEMMA4_WEIGHTS with HF's image processor / feature extractor, in the released dtype (bf16) on GPU.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from torchtitan.experiments.gemma4.audio_encoder import Gemma4AudioEncoder
from torchtitan.experiments.gemma4.mm_layers import MultimodalProjector
from torchtitan.experiments.gemma4.vision_encoder import (
    Gemma4VisionEmbedder,
    Gemma4VisionEncoder,
)

transformers = pytest.importorskip("transformers")
from transformers import (  # noqa: E402
    AutoConfig,
    AutoFeatureExtractor,
    AutoImageProcessor,
    Gemma4AudioConfig,
    Gemma4VisionConfig,
)
from transformers.models.gemma4 import modeling_gemma4 as hf  # noqa: E402
from transformers.models.gemma4_unified import (  # noqa: E402
    modeling_gemma4_unified as hfu,
)

WEIGHTS = Path(os.environ.get("GEMMA4_WEIGHTS", "./assets/hf"))
SIZES = ["E2B", "E4B", "12B", "26B-A4B", "31B"]
MODELS = [f"gemma-4-{s}{it}" for s in SIZES for it in ("", "-it")]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _randomize(model: torch.nn.Module, seed: int = 0) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(
                torch.randn(p.shape, generator=g) * 0.1 + (1.0 if p.dim() == 1 else 0)
            )


def _compare(a, b, *, exact_tol: float) -> None:
    """Relative max error, so one tolerance works for activations and gradients."""
    assert a.shape == b.shape and a.dtype == b.dtype
    scale = b.abs().max().item()
    err = (a.float() - b.float()).abs().max().item()
    assert err <= exact_tol * scale, f"max err {err:.3e} vs scale {scale:.3e}"


def _check(ours, ref, run_ours, run_ref, inputs, *, tol: float) -> None:
    results = []
    for model, run in ((ours, run_ours), (ref, run_ref)):
        leaves = [x.detach().clone().requires_grad_(x.is_floating_point()) for x in inputs]
        out = run(model, *leaves)
        g = torch.Generator().manual_seed(1)
        out.backward(torch.randn(out.shape, generator=g).to(out))
        grads = {n: p.grad for n, p in model.named_parameters()}
        grads |= {f"input{i}": x.grad for i, x in enumerate(leaves) if x.requires_grad}
        results.append((out.detach(), grads))
    (out, grads), (ref_out, ref_grads) = results
    _compare(out, ref_out, exact_tol=tol)
    assert grads.keys() == ref_grads.keys()
    for name, grad in ref_grads.items():
        assert (grads[name] is None) == (grad is None), name
        if grad is not None:
            # MIOpen's conv weight gradient is not repeatable on AMD GPUs: HF vs HF differs by
            # up to 8e-4 (relative) on this parameter between identical runs.
            noisy = DEVICE == "cuda" and name.endswith("conv.weight")
            try:
                _compare(grads[name], grad, exact_tol=max(tol, 2e-3) if noisy else tol)
            except AssertionError as e:
                raise AssertionError(f"grad {name}: {e}") from None


def _hf_vision(model, pixels, positions):
    return model(pixel_values=pixels, pixel_position_ids=positions).last_hidden_state


def _hf_audio(model, features, mask):
    out = model(features, mask)
    return out.last_hidden_state[out.attention_mask]


def _our_audio(model, features, mask):
    tokens, valid = model(features, mask)
    return tokens[valid]


def _hf_unified_vision(model, pixels, positions):
    return model(pixels, positions, return_dict=True).last_hidden_state


def _image_inputs(patch_dim: int, soft_tokens: int, grid: list[tuple[int, int]]):
    """Padded patches for images of the given (height, width) patch counts."""
    g = torch.Generator().manual_seed(2)
    length = soft_tokens * 9
    pixels = torch.zeros(len(grid), length, patch_dim)
    positions = torch.full((len(grid), length, 2), -1)
    for i, (h, w) in enumerate(grid):
        pixels[i, : h * w] = torch.rand(h * w, patch_dim, generator=g)
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        positions[i, : h * w] = torch.stack([x, y], -1).reshape(-1, 2)
    return pixels, positions


def _audio_inputs(mel: int = 128):
    g = torch.Generator().manual_seed(3)
    features = torch.randn(2, 203, mel, generator=g)
    mask = torch.ones(2, 203, dtype=torch.bool)
    mask[1, 120:] = False
    return features * mask[..., None], mask


@pytest.mark.parametrize("clipped,standardize", [(True, False), (False, True)])
def test_tiny_vision_encoder(clipped, standardize):
    cfg = Gemma4VisionConfig(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        patch_size=4,
        position_embedding_size=64,
        use_clipped_linears=clipped,
        standardize=standardize,
    )
    cfg._attn_implementation = "sdpa"
    ref = hf.Gemma4VisionModel(cfg)
    _randomize(ref)
    for name, b in ref.named_buffers():
        if name.endswith(("_min", "_max")):
            b.fill_(-0.7 if name.endswith("_min") else 0.9)
        elif name.startswith("std_"):
            b.copy_(torch.linspace(0.5, 1.5, b.numel()))
    ours = Gemma4VisionEncoder.Config(
        dim=32,
        hidden_dim=48,
        n_layers=2,
        n_heads=2,
        head_dim=16,
        patch_size=4,
        position_embedding_size=64,
        use_clipped_linears=clipped,
        standardize=standardize,
    ).build()
    ours.load_state_dict(ref.state_dict())
    inputs = _image_inputs(48, 8, [(6, 12), (6, 6)])
    _check(ours, ref, lambda m, p, i: m(p, i), _hf_vision, inputs, tol=1e-5)


def test_tiny_audio_encoder():
    cfg = Gemma4AudioConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        output_proj_dims=24,
        subsampling_conv_channels=[8, 4],
    )
    ref = hf.Gemma4AudioModel(cfg)
    _randomize(ref)
    ours = Gemma4AudioEncoder.Config(
        dim=32, out_dim=24, n_layers=2, n_heads=4, conv_channels=(8, 4)
    ).build()
    ours.load_state_dict(ref.state_dict())
    _check(ours, ref, _our_audio, _hf_audio, _audio_inputs(8), tol=1e-5)


def _load(model: str, prefix: str) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    out = {}
    for file in sorted((WEIGHTS / model).glob("*.safetensors")):
        with safe_open(file, framework="pt") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    out[key[len(prefix) :]] = f.get_tensor(key)
    return out


def _hf_config(model: str):
    if not (WEIGHTS / model / "config.json").exists():
        pytest.skip(f"no weights for {model}")
    return AutoConfig.from_pretrained(WEIGHTS / model)


def _strict_load(model: torch.nn.Module, state: dict) -> torch.nn.Module:
    # assign=True keeps the released bf16 weights and HF's fp32 non-persistent buffers.
    model.load_state_dict(state, strict=True, assign=True)
    for p in model.parameters():
        p.requires_grad_(True)
    return model.to(DEVICE)


def _real_images(model: str, unified: bool):
    if unified:  # its image processor needs torchvision; use synthetic 48x48 patches
        pixels, positions = _image_inputs(6912, 280, [(12, 18), (16, 8)])
        return pixels.to(DEVICE), positions.to(DEVICE)
    processor = AutoImageProcessor.from_pretrained(WEIGHTS / model)
    rng = np.random.default_rng(0)
    images = [
        rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        for h, w in ((480, 640), (900, 300))
    ]
    out = processor(images=images, return_tensors="pt")
    return out["pixel_values"].to(DEVICE), out["image_position_ids"].to(DEVICE)


@pytest.mark.parametrize("model", MODELS)
def test_real_vision(model):
    cfg = _hf_config(model)
    v = cfg.vision_config
    unified = cfg.model_type == "gemma4_unified"
    inputs = _real_images(model, unified)
    if unified:
        state = _load(model, "model.vision_embedder.")
        ours = _strict_load(
            Gemma4VisionEmbedder.Config(
                dim=v.mm_embed_dim,
                patch_dim=v.model_patch_size**2 * 3,
                position_embedding_size=v.mm_posemb_size,
            ).build(),
            state,
        )
        ref = hfu.Gemma4UnifiedVisionEmbedder(v, cfg.text_config)
        # HF nests the final projector inside its embedder; it is checked separately.
        del ref.multimodal_embedder
        ref.multimodal_embedder = torch.nn.Identity()
        _strict_load(ref, state)
        _check(ours, ref, lambda m, p, i: m(p, i), _hf_unified_vision, inputs, tol=0)
        return
    state = _load(model, "model.vision_tower.")
    v._attn_implementation = "sdpa"
    ref = _strict_load(hf.Gemma4VisionModel(v), state)
    ours = _strict_load(
        Gemma4VisionEncoder.Config(
            dim=v.hidden_size,
            hidden_dim=v.intermediate_size,
            n_layers=v.num_hidden_layers,
            n_heads=v.num_attention_heads,
            head_dim=v.head_dim,
            use_clipped_linears=v.use_clipped_linears,
            standardize=v.standardize,
        ).build(),
        state,
    )
    _check(ours, ref, lambda m, p, i: m(p, i), _hf_vision, inputs, tol=0)


@pytest.mark.parametrize("model", [m for m in MODELS if "E2B" in m or "E4B" in m])
def test_real_audio(model):
    cfg = _hf_config(model)
    a = cfg.audio_config
    extractor = AutoFeatureExtractor.from_pretrained(WEIGHTS / model)
    rng = np.random.default_rng(0)
    waves = [
        (0.3 * np.sin(np.arange(n) * 0.05) + 0.05 * rng.standard_normal(n)).astype(
            np.float32
        )
        for n in (48000, 23000)
    ]
    batch = extractor(
        waves, sampling_rate=16000, return_tensors="pt", padding=True
    )
    inputs = (
        batch["input_features"].to(DEVICE),
        batch["input_features_mask"].to(DEVICE),
    )
    state = _load(model, "model.audio_tower.")
    ref = _strict_load(hf.Gemma4AudioModel(a), state)
    # from_pretrained casts non-persistent buffers to the checkpoint dtype too.
    ref.to(torch.bfloat16)
    ours = _strict_load(
        Gemma4AudioEncoder.Config(
            dim=a.hidden_size,
            out_dim=a.output_proj_dims,
            n_layers=a.num_hidden_layers,
            n_heads=a.num_attention_heads,
            use_clipped_linears=a.use_clipped_linears,
        ).build(),
        state,
    )
    _check(ours, ref, _our_audio, _hf_audio, inputs, tol=0)


@pytest.mark.parametrize("model", MODELS)
def test_real_projectors(model):
    cfg = _hf_config(model)
    unified = cfg.model_type == "gemma4_unified"
    text_dim = cfg.text_config.hidden_size
    for name, mm in (("embed_vision", cfg.vision_config), ("embed_audio", cfg.audio_config)):
        if mm is None:
            continue
        state = _load(model, f"model.{name}.")
        in_dim = getattr(mm, "output_proj_dims", None) or mm.hidden_size
        cls = hfu.Gemma4UnifiedMultimodalEmbedder if unified else hf.Gemma4MultimodalEmbedder
        ref = _strict_load(cls(mm, cfg.text_config), state)
        ours = _strict_load(
            MultimodalProjector(in_dim, text_dim, cast_input=unified), state
        )
        g = torch.Generator().manual_seed(4)
        x = torch.randn(17, in_dim, generator=g).to(DEVICE)
        if not unified:
            x = x.to(torch.bfloat16)
        _check(ours, ref, lambda m, v: m(v), lambda m, v: m(v), (x,), tol=0)
