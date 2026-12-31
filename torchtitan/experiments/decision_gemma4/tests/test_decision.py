# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests with tiny Gemma 4 models and random weights.

pytest torchtitan/experiments/decision_gemma4/tests
"""

import math
import os

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.unit_tests.cpu.models.gemma4.test_gemma4_hf_parity import (
    _hf_config,
    _randomize,
)
from torchtitan.components.checkpointer import ParamCheckpointType
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import transform_model_config_
from torchtitan.models.common.attention import (
    FlexInnerAttention,
    SlidingWindowFlexInnerAttention,
)
from torchtitan.experiments.decision_gemma4.adapter_io import (
    head_from_release,
    head_to_release,
    native_to_peft,
    peft_to_native,
    PEFT_PREFIX,
    write_export,
)
from torchtitan.experiments.decision_gemma4.data import (
    DecisionProcessor,
    SlotCrossEntropyLoss,
)
from torchtitan.experiments.decision_gemma4.evaluate import evaluate, merge_adapter
from torchtitan.experiments.decision_gemma4.format import (
    encode_slot_label,
    letter_order,
    letter_prompt,
    SLOT_RANGES,
    slots_prompt,
)
from torchtitan.experiments.decision_gemma4.model import (
    decision_model_config,
    Gemma4SlotModel,
)
from torchtitan.experiments.decision_gemma4 import recipes
from torchtitan.experiments.decision_gemma4.recipes import _lora_type, lora_transform

from transformers import Gemma4ForCausalLM

FLAVOR = "debugmodel_moe"  # MoE and K-as-V global layers, as 26B-A4B

ROWS = [
    {
        "kind": "noul",
        "state": "s",
        "question": "q?",
        "options": ["false", "true"],
        "gold": 1,
    },
    {
        "kind": "score",
        "state": "t",
        "question": "how?",
        "options": [str(i) for i in range(6)],
        "gold": 4,
    },
    {
        "kind": "choice",
        "state": "u",
        "question": "which?",
        "options": ["x", "y", "z"],
        "gold": 2,
    },
]


def _config(readout: str, **kwargs):
    kwargs.setdefault("attn_backend", "sdpa")
    return decision_model_config(
        FLAVOR,
        readout=readout,
        parallelism=ParallelismConfig(),
        seq_len=64,
        **kwargs,
    )


def _build(config):
    torch.manual_seed(0)
    model = config.build()
    model.init_states()
    return model


def _hf_and_native(config):
    """A random HF tiny model, and its weights loaded into ``config``'s model."""
    torch.manual_seed(0)
    hf = Gemma4ForCausalLM(_hf_config(FLAVOR)).float().eval()
    _randomize(hf)
    native = _build(config)
    hf_sd = {
        "model.language_model." + k.removeprefix("model."): v
        for k, v in hf.state_dict().items()
        if k != "lm_head.weight"
    }
    adapter = Gemma4SlotModel.state_dict_adapter_cls(config, None)
    missing, unexpected = native.load_state_dict(adapter.from_hf(hf_sd), strict=False)
    assert not unexpected
    assert all(
        k.startswith("lm_head.") or "lora_" in k or "rope" in k for k in missing
    ), missing
    return hf, native


def _reference_slots(hf, tokens, weight, bias):
    """The released card's read-out: fp32 head on the final-norm state, soft cap 30."""
    hidden = hf.model(input_ids=tokens, use_cache=False).last_hidden_state[0].float()
    return 30.0 * torch.tanh((hidden @ weight.T + bias) / 30.0)


def test_slot_head_matches_reference():
    hf, native = _hf_and_native(_config("slots"))
    with torch.no_grad():
        # Large weights, so that the soft cap matters.
        native.lm_head.weight.normal_(std=3.0)
        native.lm_head.bias.normal_(std=10.0)
    tokens = torch.randint(0, 2048, (1, 20))
    with torch.no_grad():
        out = native.eval()(tokens)[0]
        ref = _reference_slots(hf, tokens, native.lm_head.weight, native.lm_head.bias)
    assert out.shape == (20, 24)
    assert ref.abs().max() > 20
    # The head's large weights scale up the backbones' fp32 rounding difference.
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=2e-3)
    assert native.lm_head.weight is not native.tok_embeddings.weight


def test_slot_loss_masks_inactive_slots():
    logits = torch.randn(4, 24, generator=torch.Generator().manual_seed(0)) * 3
    logits.requires_grad_()
    labels = torch.tensor([encode_slot_label(r) for r in ROWS] + [IGNORE_INDEX])
    loss, _ = SlotCrossEntropyLoss(SlotCrossEntropyLoss.Config())(
        logits, labels, torch.tensor(3)
    )
    expected = 0.0
    for i, row in enumerate(ROWS):
        start = SLOT_RANGES[row["kind"]][0]
        probs = torch.softmax(logits[i, start : start + len(row["options"])], 0)
        expected -= math.log(probs[row["gold"]].item()) / 3
    assert loss.item() == pytest.approx(expected, rel=1e-5)
    loss.backward()
    assert logits.grad[0, 2:].abs().max() == 0 and logits.grad[2, 11:].abs().max() == 0
    assert logits.grad[3].abs().max() == 0


def test_prompts():
    assert slots_prompt(ROWS[2]) == (
        "[kind] choice\n[state] u\n[question] which?\n[options]\n"
        "A) x\nB) y\nC) z\n[decision]:"
    )
    assert slots_prompt(ROWS[0]).endswith("[options]\nfalse\ntrue\n[decision]:")
    for row in ROWS:
        prompt, answer = letter_prompt(row)
        order = letter_order(row)
        assert order[" ABCDEF".index(answer[1]) - 1] == row["gold"]
        assert prompt.endswith("Answer:")


class _Tokenizer:
    def encode(self, text, *, add_bos, add_eos):
        assert not add_eos
        if len(text) == 2 and text[0] == " ":
            return [1000 + ord(text[1])]
        return ([2] if add_bos else []) + [ord(c) % 200 + 3 for c in text]


class _Context:
    tokenizer = _Tokenizer()
    max_context_length = 4096


@pytest.mark.parametrize("readout", ["letter", "slots"])
def test_processor_starts_with_bos_and_supervises_answer(readout):
    processor = DecisionProcessor.Config(readout=readout).build(context=_Context())
    sample = processor(ROWS[2], np.random.default_rng(0))
    assert sample.input_ids[0] == 2
    assert (sample.labels[:-1] == IGNORE_INDEX).all()
    expected = encode_slot_label(ROWS[2]) if readout == "slots" else 1000 + ord("C")
    assert sample.labels[-1] == expected


def test_flex_on_every_layer():
    config = _config("slots", attn_backend="flex")
    types = {type(layer.attention.inner_attention) for layer in config.layers}
    assert types == {
        FlexInnerAttention.Config,
        SlidingWindowFlexInnerAttention.Config,
    }


def test_state_dict_and_head_file_round_trip(tmp_path):
    config = _config("slots")
    model = _build(config)
    state = model.state_dict()
    adapter = Gemma4SlotModel.state_dict_adapter_cls(config, None)
    hf_sd = adapter.to_hf(state)
    assert hf_sd["decision_head.proj.weight"].shape == (24, 64)
    assert hf_sd["decision_head.proj.bias"].shape == (24,)
    back = adapter.from_hf(hf_sd)
    assert set(back) <= set(state) and {"lm_head.weight", "lm_head.bias"} <= set(back)
    for key, value in back.items():
        assert torch.equal(value, state[key]), key

    save_file(head_to_release(state), tmp_path / "head.safetensors")
    head = head_from_release(load_file(tmp_path / "head.safetensors"))
    assert torch.equal(head["lm_head.weight"], state["lm_head.weight"])
    assert torch.equal(head["lm_head.bias"], state["lm_head.bias"])


def _lora_config(rank: int, alpha: float):
    config = _config("slots")
    transform = lora_transform(rank, alpha, readout="slots")
    return transform_model_config_(config, [transform]), transform


def test_lora_targets_and_checkpoint_types():
    config, transform = _lora_config(4, 8.0)
    model = _build(config)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert {"lm_head.weight", "lm_head.bias"} <= trainable
    for name in ("wq", "wk", "wv"):
        assert f"layers.0.attention.qkv_linear.{name}.lora_a.weight" in trainable
    assert "layers.0.attention.wo.lora_b.weight" in trainable
    assert "layers.0.feed_forward.w13.lora_b.weight" in trainable
    assert "layers.0.feed_forward.w2.lora_b.weight" in trainable
    assert not any("moe" in n for n in trainable)
    assert all("lora_" in n or n.startswith("lm_head.") for n in trainable)
    kind = _lora_type(transform)
    assert kind("lm_head.bias") == ParamCheckpointType.NEW
    assert kind("layers.0.attention.wo.lora_a.weight") == ParamCheckpointType.NEW
    assert kind("tok_embeddings.weight") == ParamCheckpointType.BASE


def _peft_reference(hf, adapter, scale):
    """PEFT's merged update, applied to the HF model."""
    with torch.no_grad():
        for key, a in adapter.items():
            if key.endswith("lora_A.weight"):
                name = key.removeprefix("base_model.model.model.language_model.")
                name = "model." + name.removesuffix(".lora_A.weight")
                hf.get_submodule(name).weight += (
                    scale * adapter[key.replace(".lora_A.", ".lora_B.")] @ a
                )


@pytest.mark.parametrize("shared_w13_a", [True, False])
def test_lora_matches_peft_math_and_round_trips(shared_w13_a):
    peft_rank, peft_alpha = 4, 8.0
    rank = peft_rank if shared_w13_a else 2 * peft_rank
    config, _ = _lora_config(rank, 2.0 * rank)
    hf, native = _hf_and_native(config)
    generator = torch.Generator().manual_seed(1)
    adapter = {}
    for i, layer in enumerate(hf.model.layers):
        modules = [
            f"self_attn.{p}_proj"
            for p in "qkvo"
            if getattr(layer.self_attn, f"{p}_proj", None) is not None
        ] + [f"mlp.{p}_proj" for p in ("gate", "up", "down")]
        for module in modules:
            out_dim, in_dim = layer.get_submodule(module).weight.shape
            base = f"{PEFT_PREFIX}layers.{i}.{module}"
            adapter[f"{base}.lora_A.weight"] = (
                torch.randn(peft_rank, in_dim, generator=generator) * 0.1
            )
            adapter[f"{base}.lora_B.weight"] = (
                torch.randn(out_dim, peft_rank, generator=generator) * 0.1
            )
        if shared_w13_a:
            gate = f"{PEFT_PREFIX}layers.{i}.mlp.gate_proj.lora_A.weight"
            adapter[gate.replace("gate", "up")] = adapter[gate]
    lora = peft_to_native(
        adapter,
        rank=rank,
        alpha=2.0 * rank,
        peft_rank=peft_rank,
        peft_alpha=peft_alpha,
    )
    assert set(lora) == {k for k in native.state_dict() if "lora_" in k}
    native.load_state_dict(lora, strict=False)
    _peft_reference(hf, adapter, peft_alpha / peft_rank)
    tokens = torch.randint(0, 2048, (1, 20))
    with torch.no_grad():
        out = native.eval()(tokens)[0]
        ref = _reference_slots(hf, tokens, native.lm_head.weight, native.lm_head.bias)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

    exported = native_to_peft(native.state_dict())
    again = peft_to_native(
        exported, rank=rank, alpha=2.0 * rank, peft_rank=rank, peft_alpha=2.0 * rank
    )
    if shared_w13_a:
        for key, value in lora.items():
            torch.testing.assert_close(again[key], value)
    else:
        native.load_state_dict(again, strict=False)
        with torch.no_grad():
            torch.testing.assert_close(native(tokens)[0], out, rtol=1e-4, atol=1e-4)


def test_lora_training_lowers_the_loss():
    config, _ = _lora_config(4, 8.0)
    model = _build(config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-2)
    tokens = torch.randint(0, 2048, (30,))
    positions = torch.arange(10).repeat(3)
    labels = torch.full((30,), IGNORE_INDEX)
    for i, row in enumerate(ROWS):
        labels[10 * i + 9] = encode_slot_label(row)
    loss_fn = SlotCrossEntropyLoss(SlotCrossEntropyLoss.Config())
    losses = []
    for _ in range(15):
        optimizer.zero_grad()
        loss, _ = loss_fn(
            model(tokens, positions=positions), labels, torch.tensor(3)
        )
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0], losses


def test_export_merges_into_hf_to_the_same_logits(tmp_path):
    """adapter_io's PEFT export plus evaluate.py's merge, as used on GPU."""
    config, _ = _lora_config(4, 8.0)
    hf, native = _hf_and_native(config)
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for name, p in native.named_parameters():
            if "lora_" in name:
                p.copy_(torch.randn(p.shape, generator=generator) * 0.1)
    write_export(native.state_dict(), tmp_path, rank=4, alpha=8.0)

    wrapper = torch.nn.Module()
    wrapper.model = torch.nn.Module()
    wrapper.model.language_model = hf.model
    merge_adapter(wrapper, str(tmp_path / "adapter"))
    head = load_file(tmp_path / "head.safetensors")
    tokens = torch.randint(0, 2048, (1, 20))
    with torch.no_grad():
        out = native.eval()(tokens)[0]
        ref = _reference_slots(hf, tokens, head["proj.weight"], head["proj.bias"])
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_evaluate_reports_accuracy_and_temperature():
    rows = [dict(row, source="s") for row in ROWS]
    logits = []
    for row in rows:
        scores = torch.zeros(len(row["options"]))
        scores[row["gold"]] = 5.0
        logits.append(scores)
    report = evaluate(logits, rows, logits, rows)
    assert report["all"]["acc"] == 1.0 and report["score"]["score_mae"] < 0.2
    # Always right, so the fitted temperature only sharpens.
    assert all(t < 1 for t in report["temperature"].values())


@pytest.mark.parametrize(
    "name",
    [f"decision_gemma4_26b_{m}_{r}" for m in ("full", "lora") for r in ("letter", "slots")],
)
def test_recipes_build(name):
    if not os.path.exists(f"{recipes.HF_ASSETS}/config.json"):
        pytest.skip("needs gemma-4-26B-A4B-it under assets/hf")
    config = getattr(recipes, name)()
    assert {x.attention.inner_attention._owner for x in config.model.layers} == {
        FlexInnerAttention,
        SlidingWindowFlexInnerAttention,
    }
    assert config.activation_remat is not None
    assert config.parallelism.data_parallel_shard_degree == -1
    assert config.training.steps == 150
