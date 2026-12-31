# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""On one GPU with real weights: slots logits of torchtitan vs HF+PEFT.

Loads the base HF weights plus a PEFT adapter and head into (a) the torchtitan
model with LoRA modules and (b) HF ``Gemma4ForConditionalGeneration`` wrapped by
``peft``, and compares the 24 logits. Works for the released GEV files and for
adapters exported by adapter_io.py. Also compares gradients of the LoRA weights
and head between FlexAttention and SDPA on a packed batch.

Needs ``peft`` on PYTHONPATH.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import transform_model_config_
from torchtitan.models.decision_gemma4.model import (
    decision_model_config,
    Gemma4SlotModel,
    lora_transform,
)
from torchtitan.models.gemma4.model import Gemma4SDPAInnerAttention, GLOBAL, SLIDING

from .adapter_io import head_from_release, peft_to_native
from .data import SlotCrossEntropyLoss
from .format import encode_slot_label, SLOT_RANGES, slots_prompt


def build_native(
    weights: str, adapter: str, head_file: str, seq_len: int, dtype=torch.bfloat16
):
    config = json.loads((Path(adapter) / "adapter_config.json").read_text())
    peft_sd = load_file(Path(adapter) / "adapter_model.safetensors")
    gate_a = peft_sd[next(k for k in peft_sd if "gate_proj.lora_A" in k)]
    up_a = peft_sd[next(k for k in peft_sd if "gate_proj.lora_A" in k).replace("gate", "up")]
    # Two different A in the adapter's w13 need twice the rank (see adapter_io.py).
    rank = config["r"] * (1 if torch.equal(gate_a, up_a) else 2)
    alpha = config["lora_alpha"] / config["r"] * rank
    model_config = decision_model_config(
        "26b_a4b",
        readout="slots",
        parallelism=ParallelismConfig(),
        seq_len=seq_len,
        hf_assets_path=weights,
    )
    model_config = transform_model_config_(
        model_config, [lora_transform(rank, alpha, readout="slots")]
    )
    torch.set_default_dtype(dtype)
    with torch.device("meta"):
        model = model_config.build()
    torch.set_default_dtype(torch.float32)
    model.to_empty(device="cuda")
    model.init_states(buffer_device=torch.device("cuda"))
    model.lm_head.float()
    sd_adapter = Gemma4SlotModel.state_dict_adapter_cls(model_config, weights)
    hf_sd = {}
    for path in Path(weights).glob("*.safetensors"):
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                if key.startswith("model.language_model."):
                    hf_sd[key] = f.get_tensor(key)
    state = sd_adapter.from_hf(hf_sd)
    lora = peft_to_native(
        peft_sd,
        rank=rank,
        alpha=alpha,
        peft_rank=config["r"],
        peft_alpha=config["lora_alpha"],
    )
    state |= lora | head_from_release(load_file(head_file))
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if "rope" not in k and "cache" not in k]
    if missing or unexpected:
        raise ValueError(f"missing={missing[:5]} unexpected={unexpected[:5]}")
    return model


def use_backend(model, config_flex, backend: str) -> None:
    """Rebuild every layer's inner attention for ``backend``."""
    configs = {}
    for layer, layer_config in zip(model.layers.values(), config_flex.layers):
        attention = layer_config.attention
        inner = attention.inner_attention
        if backend == "sdpa":
            inner = Gemma4SDPAInnerAttention.Config(
                sliding_window_size=(
                    inner.sliding_window_size if attention.layer_type == SLIDING else None
                ),
                sharding_config=inner.sharding_config,
            )
        layer.attention.inner_attention = inner.build()
        configs.setdefault(type(layer.attention.inner_attention), []).append(inner)
    # The decoder builds its attention metadata from these configs.
    model._attention_metadata_configs = configs


def forward_padded(model, ids: list[int], seq_len: int) -> torch.Tensor:
    """Logits at the row's last token, with the row padded to ``seq_len`` as in training.

    Unpadded, stock FlexAttention on the global layers (head_dim 512) picks its
    decoding kernel, which does not fit ROCm's shared memory limit.
    """
    tokens = torch.zeros(seq_len, dtype=torch.long, device="cuda")
    tokens[: len(ids)] = torch.tensor(ids, device="cuda")
    positions = torch.arange(seq_len, device="cuda")
    positions[len(ids) :] -= len(ids)  # the padding is its own document
    return model(tokens, positions=positions)[len(ids) - 1]


def tokenize(tokenizer, rows):
    return [tokenizer(tokenizer.bos_token + slots_prompt(r), add_special_tokens=False)["input_ids"] for r in rows]


def main() -> None:
    from peft import PeftModel
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="./assets/hf/gemma-4-26B-A4B-it")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--head-file", required=True)
    parser.add_argument("--data", default="./assets/hf/decision_gemma4_data/eval.jsonl")
    parser.add_argument("--num-rows", type=int, default=48)
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)
    all_rows = [json.loads(x) for x in Path(args.data).read_text().splitlines()]
    rows = all_rows[:: max(1, len(all_rows) // args.num_rows)][: args.num_rows]
    # One long row, so that the sliding window (1024) is exercised.
    long_row = dict(rows[0])
    long_row["state"] = " ".join(r["state"] for r in all_rows[:40])[:9000]
    rows.append(long_row)
    tokenizer = AutoTokenizer.from_pretrained(args.weights)
    ids = tokenize(tokenizer, rows)
    seq_len = 4096
    assert max(map(len, ids)) <= seq_len

    head = load_file(args.head_file)
    W, b = head["proj.weight"].cuda().float(), head["proj.bias"].cuda().float()

    def logits_hf(backbone):
        out = []
        with torch.no_grad():
            for row_ids in ids:
                x = torch.tensor([row_ids], device="cuda")
                h = backbone(input_ids=x, use_cache=False).last_hidden_state[0, -1]
                out.append(30.0 * torch.tanh((W @ h.float() + b) / 30.0))
        return torch.stack(out)

    hf = Gemma4ForConditionalGeneration.from_pretrained(
        args.weights, dtype=dtype
    ).cuda()
    hf = PeftModel.from_pretrained(hf, args.adapter).eval()
    # HF+PEFT twice, adapter applied in the forward and merged into the weights:
    # their difference is the reference's own spread.
    unmerged = logits_hf(hf.base_model.model.model)
    hf = hf.merge_and_unload().eval()
    ref = logits_hf(hf.model)
    del hf
    torch.cuda.empty_cache()

    model = build_native(
        args.weights, args.adapter, args.head_file, seq_len, dtype
    ).eval()
    flex_config = decision_model_config(
        "26b_a4b",
        readout="slots",
        parallelism=ParallelismConfig(),
        seq_len=seq_len,
        hf_assets_path=args.weights,
    )
    report = {"dtype": args.dtype, "rows": len(rows), "max_tokens": max(map(len, ids))}

    def compare(name, out):
        diff = (out - ref).abs()
        probs = [
            (torch.softmax(a[s:e], 0), torch.softmax(c[s:e], 0))
            for a, c, r in zip(out, ref, rows)
            for s, e in [_slot_slice(r)]
        ]
        per_row = [diff[i, s:e].max().item() for i, r in enumerate(rows) for s, e in [_slot_slice(r)]]
        worst = sorted(range(len(rows)), key=lambda i: -per_row[i])[:4]
        report[name] = {
            "median_row_max_diff": sorted(per_row)[len(per_row) // 2],
            "worst_rows_(diff,tokens,kind)": [
                (round(per_row[i], 5), len(ids[i]), rows[i]["kind"]) for i in worst
            ],
            "max_logit_diff": diff.max().item(),
            "mean_logit_diff": diff.mean().item(),
            "max_prob_diff": max((a - c).abs().max().item() for a, c in probs),
            "top1_disagreements": sum(
                int(a.argmax() != c.argmax()) for a, c in probs
            ),
        }

    compare("hf_unmerged_vs_hf_merged", unmerged)
    for backend in ("flex", "sdpa"):
        use_backend(model, flex_config, backend)
        with torch.no_grad():
            single = torch.stack([forward_padded(model, x, seq_len) for x in ids])
        compare(f"torchtitan_{backend}_vs_hf_merged", single)

    tokens = torch.cat([torch.tensor(x) for x in ids]).cuda()
    positions = torch.cat([torch.arange(len(x)) for x in ids]).cuda()
    ends = torch.tensor([len(x) for x in ids]).cumsum(0).cuda() - 1
    # Gradients on one packed microbatch, as training runs it.
    packed_rows, total = [], 0
    while len(packed_rows) < len(rows) and total + len(ids[len(packed_rows)]) <= seq_len:
        total += len(ids[len(packed_rows)])
        packed_rows.append(rows[len(packed_rows)])
    labels = torch.full((total,), -100, device="cuda")
    for end, row in zip(ends.tolist(), packed_rows):
        labels[end] = encode_slot_label(row)
    packed_tokens = torch.zeros(seq_len, dtype=torch.long, device="cuda")
    packed_tokens[:total] = tokens[:total]
    packed_positions = torch.arange(seq_len, device="cuda")
    packed_positions[:total] = positions[:total]
    packed_positions[total:] -= total
    labels = torch.cat([labels, labels.new_full((seq_len - total,), -100)])
    loss_fn = SlotCrossEntropyLoss(SlotCrossEntropyLoss.Config())
    grads = {}
    for name, backend in (("flex", "flex"), ("flex_repeat", "flex"), ("sdpa", "sdpa"), ("sdpa_repeat", "sdpa")):
        use_backend(model, flex_config, backend)
        model.zero_grad(set_to_none=True)
        logits = model(packed_tokens, positions=packed_positions)
        index = (labels >= 0).nonzero().squeeze(-1)
        loss, _ = loss_fn(logits[index], labels[index], torch.tensor(len(index), device="cuda"))
        loss.backward()
        grads[name] = torch.cat(
            [p.grad.float().flatten() for p in model.parameters() if p.requires_grad and p.grad is not None]
        )
        report[f"{name}_loss"] = loss.item()

    def rel(a, c):
        return ((grads[a] - grads[c]).norm() / grads[c].norm()).item()

    report["packed_rows"] = len(packed_rows)
    report["grad_rel_flex_vs_sdpa"] = rel("flex", "sdpa")
    report["grad_rel_flex_repeat"] = rel("flex", "flex_repeat")
    report["grad_rel_sdpa_repeat"] = rel("sdpa", "sdpa_repeat")
    print(json.dumps(report, indent=1))


def _slot_slice(row):
    start = SLOT_RANGES[row["kind"]][0]
    return start, start + len(row["options"])


if __name__ == "__main__":
    main()
