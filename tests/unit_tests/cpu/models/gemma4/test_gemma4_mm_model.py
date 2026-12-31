# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tiny multimodal model vs transformers Gemma4(Unified)ForConditionalGeneration: CPU fp32, logits and gradients."""


import pytest
import torch

from torchtitan.models.gemma4 import build_model_config
from torchtitan.models.gemma4.audio_encoder import Gemma4AudioEncoder
from torchtitan.models.gemma4.flavors import _create_gemma4_config, _FLAVOR_SPECS
from torchtitan.models.gemma4.multimodal import (
    ALL_BIDIRECTIONAL,
    build_multimodal_config,
    CAUSAL,
    SLIDING_BIDIRECTIONAL,
)
from torchtitan.models.gemma4.vision_encoder import (
    Gemma4VisionEmbedder,
    Gemma4VisionEncoder,
)

from tests.unit_tests.cpu.models.gemma4.test_gemma4_hf_parity import (
    _hf_config,
    _randomize,
)
from tests.unit_tests.gpu.models.gemma4.test_gemma4_mm_parity import (
    _audio_inputs,
    _image_inputs,
)

transformers = pytest.importorskip("transformers")
import transformers as tf  # noqa: E402
from torchtitan.config.parallelism import ParallelismConfig  # noqa: E402

IMAGE, AUDIO, BOI, EOI = 2000, 2001, 2002, 2003


def _tiny_pair(kind: str):
    """(native model, HF model) with the same random weights."""
    flavor = "debugmodel" if kind == "edge" else "debugmodel_moe"
    text = _hf_config(flavor)
    mode = {
        "edge": CAUSAL,
        "bidirectional": SLIDING_BIDIRECTIONAL,
        "unified": ALL_BIDIRECTIONAL,
    }[kind]
    if mode != CAUSAL:
        text.use_bidirectional_attention = "vision"
    ids = dict(image_token_id=IMAGE, audio_token_id=AUDIO, video_token_id=2004)
    if kind == "unified":
        text.allow_global_per_layer_attribute_access = True
        spec = _FLAVOR_SPECS["debugmodel_moe"]
        text = tf.Gemma4UnifiedTextConfig(
            global_head_dim=spec["global_head_dim"],
            num_global_key_value_heads=spec["global_kv_heads"],
            final_logit_softcapping=30.0,
            **{
                k: getattr(text, k)
                for k in (
                    "vocab_size hidden_size intermediate_size num_hidden_layers num_attention_heads "
                    "num_key_value_heads head_dim "
                    "attention_k_eq_v sliding_window layer_types rope_parameters "
                    "use_bidirectional_attention max_position_embeddings"
                ).split()
                if hasattr(text, k)
            },
        )
        cfg = tf.Gemma4UnifiedConfig(
            text_config=text,
            vision_config=tf.Gemma4UnifiedVisionConfig(
                mm_embed_dim=24,
                output_proj_dims=24,
                model_patch_size=4,
                patch_size=2,
                pooling_kernel_size=2,
                mm_posemb_size=16,
            ),
            audio_config=tf.Gemma4UnifiedAudioConfig(
                audio_embed_dim=10, output_proj_dims=10, hidden_size=10
            ),
            tie_word_embeddings=True,
            **ids,
        )
        encoders = dict(
            vision_encoder=Gemma4VisionEmbedder.Config(
                dim=24, patch_dim=48, position_embedding_size=16
            ),
            vision_dim=24,
            audio_dim=10,
            unified=True,
        )
        hf_cls = tf.Gemma4UnifiedForConditionalGeneration
    else:
        vision = tf.Gemma4VisionConfig(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            patch_size=4,
            position_embedding_size=64,
        )
        audio = None
        encoders = dict(
            vision_encoder=Gemma4VisionEncoder.Config(
                dim=32,
                hidden_dim=48,
                n_layers=2,
                n_heads=2,
                head_dim=16,
                patch_size=4,
                position_embedding_size=64,
            ),
            vision_dim=32,
        )
        if kind == "edge":
            audio = tf.Gemma4AudioConfig(
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                output_proj_dims=24,
                subsampling_conv_channels=[8, 4],
            )
            encoders["audio_encoder"] = Gemma4AudioEncoder.Config(
                dim=32, out_dim=24, n_layers=2, n_heads=4, conv_channels=(8, 4)
            )
            encoders["audio_dim"] = 24
        cfg = tf.Gemma4Config(
            text_config=text,
            vision_config=vision,
            audio_config=audio,
            tie_word_embeddings=True,
            **ids,
        )
        hf_cls = tf.Gemma4ForConditionalGeneration
    cfg._attn_implementation = "eager"
    ref = hf_cls._from_config(cfg, attn_implementation="eager").float().eval()
    _randomize(ref)

    if kind == "unified":
        spec = dict(_FLAVOR_SPECS[flavor])
        for key in ("num_experts", "top_k", "moe_hidden_dim"):
            del spec[key]
        text_config = _create_gemma4_config(
            **spec, attn_backend="sdpa", seq_len=4096, parallelism=ParallelismConfig()
        )
    else:
        text_config = build_model_config(
            flavor, parallelism=ParallelismConfig(), seq_len=4096, attn_backend="sdpa"
        )
    config = build_multimodal_config(
        flavor,
        text_config=text_config,
        encoders=encoders | ids | dict(image_attention=mode),
    )
    model = config.build()
    model.init_states()
    state = _released_state(ref, kind)
    adapter = model.state_dict_adapter_cls(config, None)
    model.load_state_dict(adapter.from_hf(state), strict=True)
    # The export direction writes the released names back.
    assert set(adapter.to_hf(model.state_dict())) == set(state)
    return model, ref


def _released_state(ref: torch.nn.Module, kind: str) -> dict[str, torch.Tensor]:
    """The HF model's weights under the released checkpoint names."""
    state = {}
    for k, v in ref.state_dict().items():
        if k == "lm_head.weight":
            continue  # tied
        if kind == "unified":
            k = k.replace(
                "model.embed_vision.multimodal_embedder.", "model.embed_vision."
            )
            if k.startswith("model.embed_vision.") and "projection" not in k:
                k = k.replace("model.embed_vision.", "model.vision_embedder.")
        state[k] = v
    return state


def _document(kind: str, seed: int):
    """One document: text, an image, text, and (with audio) a clip. Returns HF-style inputs."""
    g = torch.Generator().manual_seed(seed)
    text = lambda n: torch.randint(10, 1999, (n,), generator=g)  # noqa: E731
    if kind == "unified":
        pixels, positions = _image_inputs(48, 4, [(2, 2)])
        pixels, positions = pixels[:, :4], positions[:, :4]
        n_image = 4
    else:
        pixels, positions = _image_inputs(48, 4, [(6, 6)])
        n_image = 4
    inputs = dict(pixel_values=pixels, image_position_ids=positions)
    parts = [
        text(7),
        torch.tensor([BOI]),
        torch.full((n_image,), IMAGE),
        torch.tensor([EOI]),
        text(9),
    ]
    if kind == "edge":
        features, mask = _audio_inputs(8)
        features, mask = features[1:, :40], torch.ones(1, 40, dtype=torch.bool)
        parts += [torch.full((10,), AUDIO), text(3)]
        inputs |= dict(input_features=features, input_features_mask=mask)
    if kind == "unified":
        features = torch.randn(1, 6, 10, generator=g)
        mask = torch.tensor([[True] * 5 + [False]])
        parts += [torch.full((5,), AUDIO), text(3)]
        inputs |= dict(input_features=features, input_features_mask=mask)
    return torch.cat(parts), inputs


def _mm_types(tokens):
    return (tokens == IMAGE).long() + 3 * (tokens == AUDIO).long()


@pytest.mark.parametrize("kind", ["edge", "bidirectional", "unified"])
def test_tiny_multimodal_model(kind):
    model, ref = _tiny_pair(kind)
    docs = [_document(kind, 0), _document(kind, 1)]

    ref_logits = [
        ref(
            input_ids=t[None],
            mm_token_type_ids=_mm_types(t)[None],
            use_cache=False,
            **x,
        ).logits[0]
        for t, x in docs
    ]
    # Native: both documents packed into one sequence.
    tokens = torch.cat([t for t, _ in docs])
    positions = torch.cat([torch.arange(len(t)) for t, _ in docs])
    packed = {k: torch.cat([x[k] for _, x in docs]) for k in docs[0][1]}
    logits = model(tokens, positions, **packed)
    torch.testing.assert_close(logits, torch.cat(ref_logits), atol=1e-3, rtol=1e-4)

    g = torch.Generator().manual_seed(5)
    cotangent = torch.randn(logits.shape, generator=g)
    logits.backward(cotangent)
    torch.cat(ref_logits).backward(cotangent)
    ref_grads = {n: p.grad for n, p in ref.named_parameters()}
    # The same weight under the two naming schemes is checked through a few direct probes
    # in every encoder and projector.
    probes = {
        "vision_projector.embedding_projection.weight": "model.embed_vision."
        + ("multimodal_embedder." if kind == "unified" else "")
        + "embedding_projection.weight",
        "tok_embeddings.weight": "model.language_model.embed_tokens.weight",
    }
    if kind == "unified":
        probes[
            "vision_encoder.patch_dense.weight"
        ] = "model.embed_vision.patch_dense.weight"
    else:
        probes[
            "vision_encoder.patch_embedder.input_proj.weight"
        ] = "model.vision_tower.patch_embedder.input_proj.weight"
    if kind == "edge":
        probes[
            "audio_encoder.output_proj.weight"
        ] = "model.audio_tower.output_proj.weight"
    if kind != "bidirectional":
        probes[
            "audio_projector.embedding_projection.weight"
        ] = "model.embed_audio.embedding_projection.weight"
    params = dict(model.named_parameters())
    for ours, theirs in probes.items():
        expected = ref_grads[theirs]
        grad = params[ours].grad  # lm_head is tied, so it is this parameter too
        # fp32 round-off grows with the gradient's scale.
        atol = 1e-3 * max(1.0, expected.abs().max().item())
        torch.testing.assert_close(grad, expected, atol=atol, rtol=0, msg=ours)


@pytest.mark.parametrize("kind", ["edge", "bidirectional"])
def test_tiny_video(kind):
    """Video frames go through the vision encoder into video placeholders, one block each."""
    model, ref = _tiny_pair(kind)
    pixels, positions = _image_inputs(48, 4, [(6, 6), (6, 3)])
    g = torch.Generator().manual_seed(8)
    text = lambda n: torch.randint(10, 1999, (n,), generator=g)  # noqa: E731
    frame = lambda n: torch.full((n,), 2004)  # noqa: E731
    tokens = torch.cat([text(5), frame(4), text(2), frame(2), text(6)])
    expected = ref(
        input_ids=tokens[None],
        mm_token_type_ids=2 * (tokens == 2004).long()[None],
        pixel_values_videos=pixels,
        video_position_ids=positions,
        num_frames_per_video=torch.tensor([2]),
        use_cache=False,
    ).logits[0]
    logits = model(tokens, pixel_values_videos=pixels, video_position_ids=positions)
    torch.testing.assert_close(logits, expected, atol=1e-3, rtol=1e-4)


def test_tiny_missing_media_raises():
    model, _ = _tiny_pair("edge")
    tokens, inputs = _document("edge", 0)
    with pytest.raises(ValueError, match="without image pixels"):
        model(tokens)
    inputs["pixel_values"], inputs["image_position_ids"] = _image_inputs(
        48, 4, [(6, 6), (6, 6)]
    )
    with pytest.raises(ValueError, match="soft tokens for"):
        model(tokens, **inputs)
