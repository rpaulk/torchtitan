# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Released multimodal checkpoints vs transformers, one large GPU.

Every key loads; decoder inputs are bit-exact in bf16 and logits are compared in fp32.
Set GEMMA4_MM_REAL=e2b,e4b,... to select sizes.
"""

import gc
import os

import pytest
import torch

from torchtitan.models.gemma4.multimodal import build_multimodal_config

from .test_gemma4_mm_parity import _audio_inputs, _load, _real_images, WEIGHTS

transformers = pytest.importorskip("transformers")
import transformers as tf  # noqa: E402

REAL = {
    "e2b": "gemma-4-E2B",
    "e4b": "gemma-4-E4B",
    "12b": "gemma-4-12B",
    "26b_a4b": "gemma-4-26B-A4B",
    "31b": "gemma-4-31B",
}


def _real_inputs(name: str, cfg):
    unified = cfg.model_type == "gemma4_unified"
    pixels, positions = _real_images(name, unified)
    k2 = 1 if unified else 9
    n_image = ((positions != -1).all(-1).sum(-1) // k2).tolist()
    g = torch.Generator().manual_seed(7)
    text = lambda n: torch.randint(1000, 200000, (n,), generator=g)  # noqa: E731
    parts = [text(600)]  # longer than the 512-token sliding window of E2B/E4B
    for n in n_image:
        parts += [
            torch.tensor([cfg.boi_token_id]),
            torch.full((n,), cfg.image_token_id),
            torch.tensor([cfg.eoi_token_id]),
            text(12),
        ]
    inputs = dict(pixel_values=pixels, image_position_ids=positions)
    if cfg.audio_config is not None:
        if unified:
            features = torch.rand(1, 50, 640, generator=g) - 0.5
            mask = torch.ones(1, 50, dtype=torch.bool)
            n_audio = 50
        else:
            features, mask = _audio_inputs(128)
            features, mask = features[:1], mask[:1]
            n_audio = int(mask[:, ::2][:, ::2].sum())
        parts += [torch.full((n_audio,), cfg.audio_token_id), text(8)]
        inputs |= dict(input_features=features, input_features_mask=mask)
    return torch.cat(parts).cuda(), {k: v.cuda() for k, v in inputs.items()}


def _first_layer_input(module: torch.nn.Module, store: list):
    def hook(mod, args, kwargs):
        store.append((args[0] if args else kwargs["hidden_states"]).detach().cpu())

    return module.register_forward_pre_hook(hook, with_kwargs=True)


def _run_hf(name, cfg, dtype, tokens, inputs, *, layers=None, **load_kwargs):
    """Decoder inputs and logits; ``layers`` collects each decoder layer's (input, output)."""
    ref = (
        tf.AutoModelForImageTextToText.from_pretrained(
            WEIGHTS / name, dtype=dtype, **load_kwargs
        )
        .cuda()
        .eval()
    )
    seen = []
    handle = _first_layer_input(ref.model.language_model.layers[0], seen)
    if layers is not None:

        def record(mod, args, kwargs, out):
            x = args[0] if args else kwargs["hidden_states"]
            layers.append((x[0].cpu(), out[0].cpu()))

        for layer in ref.model.language_model.layers:
            layer.register_forward_hook(record, with_kwargs=True)
    types = (tokens == cfg.image_token_id).long() + 3 * (
        tokens == cfg.audio_token_id
    ).long()
    with torch.no_grad():
        logits = (
            ref(
                input_ids=tokens[None],
                mm_token_type_ids=types[None],
                use_cache=False,
                **inputs,
            )
            .logits[0]
            .cpu()
        )
    handle.remove()
    return seen[0].squeeze(0), logits


def _run_native(flavor, name, dtype, tokens, inputs, *, hf_layers=None):
    """``hf_layers`` teacher-forces every layer with HF's input and returns, instead of the
    decoder inputs, each layer's largest per-token error relative to that token's size."""
    with torch.device("meta"):
        model = build_multimodal_config(flavor, seq_len=4096).build()
    model.to(dtype)
    model.to_empty(device="cuda")
    model.init_states()
    hf_state = _load(name, "")
    adapter = model.state_dict_adapter_cls(
        build_multimodal_config(flavor, seq_len=4096), None
    )
    # strict: nothing missing, nothing unused
    model.load_state_dict(adapter.from_hf(hf_state), strict=True)
    seen, errors = [], []
    handle = _first_layer_input(next(iter(model.layers.values())), seen)
    if hf_layers is not None:
        for layer, (x, expected) in zip(model.layers.values(), hf_layers, strict=True):
            layer.register_forward_pre_hook(
                lambda mod, args, x=x: (x.to(args[0]), *args[1:])
            )

            def compare(mod, args, out, expected=expected):
                e = expected.to(out.device)
                scale = e.abs().amax(-1).clamp(min=1)
                errors.append(((out - e).abs().amax(-1) / scale).max().item())

            layer.register_forward_hook(compare)
    with torch.no_grad():
        logits = model(tokens, **inputs).cpu()
    handle.remove()
    return (seen[0] if hf_layers is None else errors), logits


def _free():
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("flavor", list(REAL))
def test_real_multimodal_model(flavor):
    selected = os.environ.get("GEMMA4_MM_REAL", "")
    name = REAL[flavor]
    if flavor not in selected.split(",") or not (WEIGHTS / name).exists():
        pytest.skip("set GEMMA4_MM_REAL to run (needs a large GPU)")
    cfg = tf.AutoConfig.from_pretrained(WEIGHTS / name)
    tokens, inputs = _real_inputs(name, cfg)

    def gap(a, b):
        a, b = a.float(), b.float()
        kl = torch.nn.functional.kl_div(
            a.log_softmax(-1), b.log_softmax(-1), log_target=True, reduction="batchmean"
        ).item()
        diff = (a - b).abs()
        top1 = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
        return dict(max=diff.max().item(), mean=diff.mean().item(), top1=top1, kl=kl)

    out, hf_layers = {}, []
    for dtype in (torch.float32, torch.bfloat16):
        out["hf", dtype] = _run_hf(
            name,
            cfg,
            dtype,
            tokens,
            inputs,
            layers=hf_layers if dtype == torch.float32 else None,
        )
        _free()
        out["native", dtype] = _run_native(flavor, name, dtype, tokens, inputs)
        _free()
    errors, _ = _run_native(
        flavor, name, torch.float32, tokens, inputs, hf_layers=hf_layers
    )
    _free()
    _, eager32 = _run_hf(
        name, cfg, torch.float32, tokens, inputs, attn_implementation="eager"
    )
    _free()
    (ref32_h, ref32), (h32, logits32) = (
        out["hf", torch.float32],
        out["native", torch.float32],
    )
    (ref16_h, ref16), (h16, logits16) = (
        out["hf", torch.bfloat16],
        out["native", torch.bfloat16],
    )
    # HF against itself (eager vs sdpa attention) is the fp32 noise floor: with these random
    # images a single flipped expert or large activation changes many logits.
    fp32, hf_fp32_noise = gap(logits32, ref32), gap(eager32, ref32)
    fp32_eager = gap(logits32, eager32)
    hf_noise, ours_noise = gap(ref16, ref32), gap(logits16, ref32)
    report = (
        f"{flavor}: fp32 native vs HF sdpa {fp32}, native vs HF eager {fp32_eager}, "
        f"HF eager vs HF sdpa {hf_fp32_noise}; bf16 HF {hf_noise}, native {ours_noise}; "
        f"fp32 worst layer given HF's input {max(errors):.2e}"
    )
    # Everything this port adds is bit-exact: the decoder's inputs in bf16.
    assert torch.equal(h16, ref16_h), f"bf16 decoder inputs differ; {report}"
    torch.testing.assert_close(h32, ref32_h, atol=1e-3, rtol=1e-4, msg=report)
    # End-to-end logits amplify round-off on these inputs (HF sdpa vs eager does too), so
    # the decoder is gated layer by layer on HF's own layer inputs.
    assert max(errors) < 1e-4, report
    # The decoder's bf16 rounding is no worse than the reference's own.
    assert ours_noise["kl"] < 2 * hf_noise["kl"] + 1e-4, report
