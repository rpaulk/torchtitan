#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF vs torchtitan numerics for Gemma 4 on a released checkpoint.

The HF safetensors load into the torchtitan multimodal model through its state
dict adapter (strict: no missing or unused keys). Text, image and (where the
size has audio) audio prompts from the HF processor run through both models;
the script reports per-token KL(HF || torchtitan), top-1 agreement and the
largest logit difference, and exits nonzero if any KL exceeds ``--max_kl``.

Usage:
    python -m scripts.checkpoint_conversion.numerical_tests_gemma4 \\
        --hf_model_path assets/hf/gemma-4-E2B --model_flavor e2b --device cpu
"""

import argparse
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from torchtitan.models.gemma4 import build_multimodal_config
from transformers import AutoModelForImageTextToText, AutoProcessor

_TEXT_KEYS = ("input_ids", "attention_mask", "mm_token_type_ids")


def build_prompts(processor, *, audio: bool) -> dict[str, dict[str, torch.Tensor]]:
    rng = np.random.default_rng(0)
    prompts = {
        "text": processor(
            text="The quick brown fox jumps over the lazy dog. Then it",
            return_tensors="pt",
        ),
        "image": processor(
            text=f"Describe this image: {processor.image_token}",
            images=[rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)],
            return_tensors="pt",
        ),
    }
    if audio:
        prompts["audio"] = processor(
            text=f"Transcribe: {processor.audio_token}",
            audio=[(rng.standard_normal(32000) * 0.1).astype(np.float32)],
            return_tensors="pt",
        )
    return prompts


@torch.no_grad()
def run_hf(path, prompts, dtype, device):
    # transformers' default attention: SDPA where supported (not the audio tower).
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype).to(device)
    model.eval()
    out = {}
    for name, inputs in prompts.items():
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out[name] = model(**inputs, use_cache=False).logits[0].float().cpu()
    return out


def _load_safetensors(path: str) -> dict[str, torch.Tensor]:
    state = {}
    for file in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(file, framework="pt") as f:
            state |= {key: f.get_tensor(key) for key in f.keys()}
    return state


@torch.no_grad()
def run_tt(path, flavor, prompts, dtype, device):
    seq_len = max(p["input_ids"].shape[-1] for p in prompts.values())
    config = build_multimodal_config(flavor, seq_len=max(seq_len, 256))
    with torch.device("meta"):
        model = config.build()
    model.to(dtype)
    model.to_empty(device=device)
    model.init_states()
    adapter = model.state_dict_adapter_cls(config, None)
    model.load_state_dict(adapter.from_hf(_load_safetensors(path)), strict=True)
    model.eval()
    out = {}
    for name, inputs in prompts.items():
        media = {
            k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
            if k not in _TEXT_KEYS
        }
        logits = model(inputs["input_ids"][0].to(device), **media)
        out[name] = logits.float().cpu()
    return out


def compare(name: str, ref: torch.Tensor, ours: torch.Tensor) -> float:
    kl = F.kl_div(
        ours.log_softmax(-1),
        ref.log_softmax(-1),
        log_target=True,
        reduction="batchmean",
    ).item()
    top1 = (ref.argmax(-1) == ours.argmax(-1)).float().mean().item()
    max_diff = (ref - ours).abs().max().item()
    print(
        f"  {name:6s} tokens={ref.shape[0]:4d}  KL={kl:.3e}  top1={top1:.1%}  "
        f"max|dlogit|={max_diff:.3e}"
    )
    return kl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hf_model_path", required=True)
    parser.add_argument("--model_flavor", required=True)
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--max_kl", type=float, default=1e-4)
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)
    processor = AutoProcessor.from_pretrained(args.hf_model_path)
    audio = build_multimodal_config(args.model_flavor).audio_dim is not None
    prompts = build_prompts(processor, audio=audio)
    hf = run_hf(args.hf_model_path, prompts, dtype, args.device)
    tt = run_tt(args.hf_model_path, args.model_flavor, prompts, dtype, args.device)

    print(f"{args.model_flavor} ({args.dtype}, {args.device}): HF vs torchtitan")
    kls = [compare(name, hf[name], tt[name]) for name in prompts]
    if max(kls) > args.max_kl:
        raise SystemExit(f"FAIL: KL {max(kls):.3e} > {args.max_kl:.0e}")
    print("PASS")


if __name__ == "__main__":
    main()
