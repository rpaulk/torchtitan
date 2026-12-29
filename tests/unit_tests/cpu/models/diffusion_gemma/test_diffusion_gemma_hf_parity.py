# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tiny models, CPU fp32: native DiffusionGemma vs transformers DiffusionGemmaForBlockDiffusion."""

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention

from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.diffusion_gemma import (
    build_model_config,
    model as diffusion_model,
)
from torchtitan.models.diffusion_gemma.flavors import _DEBUG
from torchtitan.models.diffusion_gemma.generate import generate, SamplingConfig
from torchtitan.models.diffusion_gemma.objective import (
    diffusion_batch,
    DiffusionGemmaLoss,
)
from torchtitan.models.gemma4.flavors import layer_types
from tests.unit_tests.gpu.models.gemma4.test_gemma4_mm_parity import _image_inputs

tf = pytest.importorskip("transformers")
if not hasattr(tf, "DiffusionGemmaForBlockDiffusion"):
    pytest.skip("this transformers has no DiffusionGemma", allow_module_level=True)

SPEC = _DEBUG["spec"]
CANVAS = _DEBUG["canvas_length"]
IMAGE = _DEBUG["encoders"]["image_token_id"]
VOCAB = SPEC["vocab_size"]
WINDOW = SPEC["sliding_window"]


def _hf_config():
    types = [
        "full_attention" if t == "global" else "sliding_attention"
        for t in layer_types(SPEC["n_layers"], SPEC["global_every"])
    ]
    text = tf.DiffusionGemmaTextConfig(
        vocab_size=VOCAB,
        hidden_size=SPEC["dim"],
        intermediate_size=SPEC["hidden_dim"],
        num_hidden_layers=SPEC["n_layers"],
        num_attention_heads=SPEC["n_heads"],
        num_key_value_heads=SPEC["n_kv_heads"],
        num_global_key_value_heads=SPEC["global_kv_heads"],
        head_dim=SPEC["head_dim"],
        global_head_dim=SPEC["global_head_dim"],
        sliding_window=WINDOW,
        layer_types=types,
        num_experts=SPEC["num_experts"],
        top_k_experts=SPEC["top_k"],
        moe_intermediate_size=SPEC["moe_hidden_dim"],
        max_position_embeddings=4096,
        use_bidirectional_attention="vision",
    )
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
    return tf.DiffusionGemmaConfig(
        text_config=text,
        vision_config=vision,
        canvas_length=CANVAS,
        image_token_id=IMAGE,
    )


def _released_state(ref):
    """The HF model's weights under the released checkpoint names (tied text weights once,
    under the decoder; the encoder's layer_scalar buffers also)."""
    state = {}
    for key, value in ref.state_dict().items():
        if key == "lm_head.weight":
            continue
        if key.startswith("model.encoder.language_model.") and not key.endswith(
            "layer_scalar"
        ):
            continue
        state[key] = value.detach().clone()
    return state


def _pair(attn_backend="sdpa", *, spread=1.0):
    """``spread`` scales the random perturbation; random weights amplify round-off layer by
    layer, so tests comparing sampled tokens use a small one."""
    torch.manual_seed(0)
    ref = tf.DiffusionGemmaForBlockDiffusion._from_config(
        _hf_config(), attn_implementation="eager"
    )
    ref = ref.float().eval()
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, p in ref.named_parameters(remove_duplicate=False):
            noise = torch.randn(p.shape, generator=g)
            p.copy_(noise * spread * (0.1 if p.dim() > 1 else 0.2) + (p.dim() == 1))
        for i, layer in enumerate(ref.model.decoder.layers):
            layer.layer_scalar.fill_(0.5 + 0.1 * i)
            ref.model.encoder.language_model.layers[i].layer_scalar.fill_(0.5 + 0.1 * i)
    config = build_model_config(
        "debugmodel",
        parallelism=ParallelismConfig(),
        seq_len=256,
        attn_backend=attn_backend,
    )
    model = config.build()
    model.init_states()
    adapter = model.state_dict_adapter_cls(config, None)
    state = _released_state(ref)
    model.load_state_dict(adapter.from_hf(state), strict=True)
    assert set(adapter.to_hf(model.state_dict())) == set(state)
    for key, value in adapter.to_hf(model.state_dict()).items():
        assert torch.equal(value, state[key]), key
    return config, model, ref


def _tokens(n, seed, low=10, high=1900):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(low, high, (n,), generator=g)


def _prompt(image: bool, length: int):
    if not image:
        return _tokens(length, 1), {}
    pixels, positions = _image_inputs(48, 4, [(6, 6)])
    tokens = torch.cat([_tokens(5, 1), torch.full((4,), IMAGE), _tokens(length - 9, 2)])
    return tokens, dict(pixel_values=pixels, image_position_ids=positions)


def _mm_types(tokens):
    return (tokens == IMAGE).long()[None]


@pytest.mark.parametrize("image", [False, True])
@pytest.mark.parametrize("length", [11, 30])  # shorter and longer than the window of 8
@pytest.mark.parametrize("sc", [False, True])
def test_logits_and_gradients_match_hf(image, length, sc):
    _, model, ref = _pair()
    tokens, media = _prompt(image, length)
    canvas = _tokens(CANVAS, 3, 0, VOCAB)
    sc_logits = (
        torch.randn(1, CANVAS, VOCAB, generator=torch.Generator().manual_seed(4))
        if sc
        else None
    )
    out = ref(
        input_ids=tokens[None],
        decoder_input_ids=canvas[None],
        self_conditioning_logits=sc_logits,
        mm_token_type_ids=_mm_types(tokens),
        **media,
    )
    hidden, cache = model.encode(tokens, **media)
    logits = model.decode(canvas, cache, self_conditioning_logits=sc_logits)
    torch.testing.assert_close(
        hidden, out.encoder_last_hidden_state[0], atol=1e-3, rtol=1e-4
    )
    torch.testing.assert_close(logits, out.logits[0], atol=1e-3, rtol=1e-4)

    cotangent = torch.randn(logits.shape, generator=torch.Generator().manual_seed(5))
    logits.backward(cotangent)
    out.logits[0].backward(cotangent)
    _assert_grads(model, ref, image=image, sc=sc)


def _assert_grads(model, ref, *, image, sc):
    """Every parameter: HF's gradient under the released name (the encoder's and decoder's
    text weights are one parameter in both)."""
    ref_grads = {}
    for name, p in ref.named_parameters(remove_duplicate=False):
        ref_grads[name] = torch.zeros_like(p) if p.grad is None else p.grad
    ours = {
        n: torch.zeros_like(p) if p.grad is None else p.grad
        for n, p in model.named_parameters()
    }
    ours.pop("lm_head.weight", None)
    adapter = model.state_dict_adapter_cls(model.config, None)
    converted = adapter.to_hf(
        {**ours, **{n: b for n, b in model.named_buffers() if "layer_scalar" in n}}
    )
    checked = 0
    for name, grad in converted.items():
        if name.endswith("layer_scalar"):
            continue
        expected = ref_grads[name]
        atol = 3e-3 * max(1.0, expected.abs().max().item())  # HF eager vs sdpa: ~1e-3
        torch.testing.assert_close(grad, expected, atol=atol, rtol=0, msg=name)
        checked += 1
    assert checked >= len(ours)


def test_sdpa_masks_have_one_row_per_query():
    """A [1, K] mask left to broadcast is wrong in bf16 SDPA on ROCm."""
    visible = torch.tensor([False, True, True, True, True])
    mask = diffusion_model.attention_mask(
        lambda q_idx, kv_idx: visible[kv_idx],
        3,
        5,
        backend="sdpa",
        device=torch.device("cpu"),
    )
    assert mask.shape == (3, 5) and (mask == visible).all()


def test_flex_matches_sdpa(monkeypatch):
    """FlexAttention on every layer, encoder (with an image) and decoder."""
    monkeypatch.setattr(diffusion_model, "MIN_FLEX_QUERIES", 0)
    # Uncompiled: this checks the masks, and Inductor's CPU code for them does not compile.
    monkeypatch.setattr(FlexInnerAttention, "_compiled_flex_attn", flex_attention)
    _, model, ref = _pair("flex")
    tokens, media = _prompt(True, 30)
    canvas = _tokens(CANVAS, 3, 0, VOCAB)
    with torch.no_grad():
        out = ref(
            input_ids=tokens[None],
            decoder_input_ids=canvas[None],
            mm_token_type_ids=_mm_types(tokens),
            **media,
        )
        logits = model(tokens, canvas_ids=canvas, **media)
    torch.testing.assert_close(logits, out.logits[0], atol=1e-3, rtol=1e-4)


def test_generate_stops_at_eos_and_pads(monkeypatch):
    _, model, ref = _pair(spread=0.3)
    tokens, _ = _prompt(False, 14)
    monkeypatch.setattr(
        torch, "multinomial", lambda p, num_samples: p.argmax(-1, keepdim=True)
    )
    settings = dict(max_new_tokens=3 * CANVAS, max_denoising_steps=4)
    torch.manual_seed(3)
    first = generate(model, tokens, SamplingConfig(**settings, eos_token_id=()))
    eos = int(first[tokens.numel() + 2])
    torch.manual_seed(3)
    out = generate(model, tokens, SamplingConfig(**settings, eos_token_id=(eos,)))
    stop = tokens.numel() + int((first[tokens.numel() :] == eos).int().argmax())
    assert out.numel() == tokens.numel() + CANVAS
    assert out[stop] == eos and (out[stop + 1 :] == 0).all()
    torch.manual_seed(3)
    expected = ref.generate(
        tokens[None],
        sampler_config=tf.EntropyBoundSamplerConfig(entropy_bound=0.1),
        eos_token_id=[eos],
        t_min=0.4,
        t_max=0.8,
        stability_threshold=1,
        confidence_threshold=0.005,
        pad_token_id=0,
        disable_compile=True,
        **settings,
    ).sequences[0]
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("image", [False, True])
def test_generate_matches_hf_tokens(image, monkeypatch):
    """Same seed, same tokens: sampling, stopping, the incremental cache and EOS padding.

    Multinomial draws are replaced by the argmax: with 2048 near-uniform tokens, fp32 round-off
    between the two models flips a draw now and then, and the canvases diverge from there.
    """
    monkeypatch.setattr(
        torch, "multinomial", lambda p, num_samples: p.argmax(-1, keepdim=True)
    )
    _, model, ref = _pair(spread=0.3)
    tokens, media = _prompt(image, 14)
    settings = dict(
        max_new_tokens=3 * CANVAS,
        max_denoising_steps=4,  # each step conditions on the last: more amplify round-off

        entropy_bound=3.0,
        confidence_threshold=8.0,  # stop as soon as the argmax repeats
        eos_token_id=(VOCAB - 1,),
    )
    hf_kwargs = dict(settings)
    hf_kwargs["sampler_config"] = tf.EntropyBoundSamplerConfig(
        entropy_bound=hf_kwargs.pop("entropy_bound")
    )
    hf_kwargs["eos_token_id"] = list(hf_kwargs["eos_token_id"])
    if image:
        hf_kwargs["mm_token_type_ids"] = _mm_types(tokens)
    torch.manual_seed(11)
    expected = ref.generate(
        tokens[None],
        t_min=0.4,
        t_max=0.8,
        stability_threshold=1,
        pad_token_id=0,
        disable_compile=True,
        **hf_kwargs,
        **media,
    ).sequences[0]
    torch.manual_seed(11)
    out = generate(model, tokens, SamplingConfig(**settings), **media)
    assert expected.numel() == tokens.numel() + 3 * CANVAS
    torch.testing.assert_close(out, expected)


def _trl_loss(ref, full, prefix, response, seed):
    """TRL sft_diffusion_gemma.compute_loss at batch size 1, on the HF model."""
    input_ids = full[None]
    attention_mask = torch.ones_like(input_ids)
    torch.manual_seed(seed)
    num_blocks = (response - 1) // CANVAS + 1
    block = int((torch.rand(1) * num_blocks).long())
    cutoff = prefix + block * CANVAS
    offsets = torch.arange(CANVAS)
    in_response = offsets < response - block * CANVAS
    target = torch.where(
        in_response, full[(cutoff + offsets).clamp(max=full.numel() - 1)], 1
    )[None]
    t = 1e-4 + (1 - 2e-4) * torch.rand(1, 1)
    corrupt = torch.rand(1, CANVAS) < t
    noise = torch.randint(VOCAB, (1, CANVAS))
    canvas = torch.where(corrupt, noise, target)
    cache_mask = torch.arange(full.numel())[None] < cutoff
    kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        decoder_input_ids=canvas,
        decoder_attention_mask=torch.cat(
            [cache_mask, torch.ones(1, CANVAS, dtype=torch.bool)], 1
        ),
        decoder_position_ids=cutoff + offsets[None],
    )
    with torch.no_grad():
        kwargs["self_conditioning_logits"] = ref(**kwargs).logits
    kwargs["self_conditioning_mask"] = torch.rand(1) < 0.5
    out = ref(**kwargs)
    diffusion = F.cross_entropy(out.logits[0], target[0])
    hidden = out.encoder_last_hidden_state
    encoder = torch.tanh((hidden @ ref.lm_head.weight.t()) / 30) * 30
    ar = F.cross_entropy(encoder[0, :-1], full[1:])
    return diffusion + ar, block, bool(kwargs["self_conditioning_mask"])


def test_training_loss_and_gradients_match_trl_objective():
    """Short and long prompts, several blocks and both self-conditioning branches."""
    seen = set()
    for seed in range(8):
        _, model, ref = _pair(spread=0.3)
        prefix, response = 6 + seed * 2, 2 * CANVAS + 3
        full = _tokens(prefix + response, seed)
        expected, block, sc = _trl_loss(ref, full, prefix, response, 100 + seed)
        seen.add((block, sc))

        # The collator's view: next-token pairs, labels on the response, padding.
        seq_len = 64
        n = full.numel() - 1
        input_ids = F.pad(full[:-1], (0, seq_len - n))
        labels = full[1:].clone()
        labels[: prefix - 1] = IGNORE_INDEX
        labels = F.pad(labels, (0, seq_len - n), value=IGNORE_INDEX)
        positions = F.pad(torch.arange(n), (0, seq_len - n))
        padding = torch.arange(seq_len) >= n
        torch.manual_seed(100 + seed)
        batch = diffusion_batch(
            input_ids,
            labels,
            positions,
            padding,
            canvas_length=CANVAS,
            vocab_size=VOCAB,
            eos_token_id=1,
        )
        pred = model(
            batch.tokens,
            canvas_ids=batch.canvas_ids,
            cutoff=batch.cutoff,
            prefix_length=batch.length,
            self_conditioning=batch.self_conditioning,
        )
        loss_fn = DiffusionGemmaLoss.Config(canvas_length=CANVAS).build()
        loss, _ = loss_fn(pred, batch.labels)
        torch.testing.assert_close(loss, expected, atol=1e-4, rtol=1e-5)
        loss.backward()
        expected.backward()
        _assert_grads(model, ref, image=False, sc=sc)
    assert len({b for b, _ in seen}) > 1 and {s for _, s in seen} == {True, False}, seen
