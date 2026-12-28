# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FSDP, TP and FSDP x TP match 1 GPU for the Gemma 4 recipes, real weights.

Both sides run the recipe's ``TrainingEngine`` (attention backend, precision, full
remat, chunked loss, AdamW with clipping) on the same global batch of 8
microbatches, split evenly over the data-parallel ranks. The initial weights must
be bitwise equal to the 1-GPU run's. Loss, every parameter gradient and the update
of one optimizer step are compared with a tolerance set by a second 1-GPU run:

- FSDP: the recipe as is; the second run is a plain repeat. 26B-A4B and 31B
  cannot take the optimizer step on 1 GPU (fp32 weights, gradients and AdamW
  moments are 16 bytes per parameter), so their 1-GPU runs stop after the
  backward. Loss and gradients are compared as for the other flavors, and the
  8-GPU step is still checked against its own weights and gradients.
- TP, FSDP x TP (E2B and 12B): TP sums partial matmul results across ranks, so it rounds
  differently. These run in fp32 on shorter microbatches, and the spread is the
  worst, per parameter, of five 1-GPU runs with every weight moved by one ulp
  (five seeds), which measures how much rounding alone moves the gradients. In
  bf16, or at 4096 tokens, that is tens of percent for some parameters.

The optimizer step is not compared between runs: AdamW's first step is close to
lr * sign(grad), so near-zero gradient elements flip with rounding. Instead each
run's updated weights and AdamW moments are compared with the step computed on
whole tensors from its own initial weights and gradients, and its gradient norm
with the norm of those gradients. Only the first step is covered; resuming
optimizer state is in test_gemma4_resume.py.

Both of those sides are wrapped in FSDP units, and E2B's KV-shared layers take
K/V from another unit, so the gradients of the K/V producer layers are also
checked against HF (fp32 on both sides, 1 GPU).

The tests of the pass rules themselves (``test_gradient_rule_*``,
``test_optimizer_rule_*``) run on CPU. The others need up to 8 GPUs and the HF
weights under ``$GEMMA4_WEIGHTS_DIR`` (default ``./assets/hf``); skipped otherwise.
``GEMMA4_PARITY_SEQ_LEN`` changes the tokens per microbatch, ``GEMMA4_PARITY_DIR``
keeps the dumped gradients (tens of GiB for 12B, over 100 GiB for 31B). The
dumps go to pytest's temporary directory; move it off a RAM disk with
``--basetemp`` for the large flavors. ``GEMMA4_PARITY_TP_SEQ_LEN``
changes the TP microbatch length.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
import queue
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

WEIGHTS_DIR = Path(os.environ.get("GEMMA4_WEIGHTS_DIR", "./assets/hf"))
SEQ_LEN = int(os.environ.get("GEMMA4_PARITY_SEQ_LEN", "4096"))
NUM_MICROBATCHES = 8
_DOCS_PER_MICROBATCH = 3
_FLAVORS = {
    "e2b": "gemma-4-E2B",
    "e4b": "gemma-4-E4B",
    "12b": "gemma-4-12B",
    "26b_a4b": "gemma-4-26B-A4B",
    "31b": "gemma-4-31B",
}
_TP_FLAVORS = ["e2b", "12b"]
# The optimizer step does not fit on one GPU.
_NO_STEP_ON_1GPU = {"26b_a4b", "31b"}
# A parameter may differ from the 1-GPU run by this many times the 1-GPU repeat
# spread, or by the floor when the repeats agree more closely than that.
# Correct TP and FSDP x TP gradients above the floor are within 1.8 times the worst
# of the nudge runs (E2B and 12B, the largest difference 5e-3). The factor therefore
# also lets through a real error of up to 4 times the nudge spread.
_SPREAD_FACTOR = 4.0
_GRAD_FLOOR = 1e-3
_NUDGE_SEEDS = 5
# Correct runs: at most 5.6 ulps. Skipping weight decay alone would be above 16.
_UPDATE_ULPS = 16.0
# Grad norm and AdamW moments of a correct run: at most 8e-7.
_OPTIM_REL = 1e-5
_LOSS_FLOOR = 1e-5
# name -> (GPUs, tensor parallel degree). FSDP takes the remaining ranks.
_TP_LAYOUTS = {"tp2": (2, 2), "fsdp4_tp2": (8, 2)}
_TP_SEQ_LEN = int(os.environ.get("GEMMA4_PARITY_TP_SEQ_LEN", "512"))


def _microbatches(tokenizer_path: str, seq_len: int):
    """Real text, several documents per microbatch, identical in every process."""
    from transformers import AutoTokenizer

    from torchtitan.components.data.types import TokenizedTrainingMicrobatch

    needed = NUM_MICROBATCHES * (seq_len + _DOCS_PER_MICROBATCH)
    root = Path(__file__).parents[5] / "torchtitan"
    # models/ only adds text for long microbatches; short ones end in components/.
    text = "".join(
        path.read_text()
        for folder in ("components", "models")
        for path in sorted((root / folder).rglob("*.py"))
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    assert len(ids) >= needed, "not enough text for the global batch"

    microbatches, start = [], 0
    for _ in range(NUM_MICROBATCHES):
        inputs, labels, positions = [], [], []
        # Uneven lengths, so document boundaries fall inside sliding windows.
        lengths = [seq_len // 2, seq_len // 3]
        lengths.append(seq_len - sum(lengths))
        for length in lengths:
            document = torch.tensor(ids[start : start + length + 1])
            start += length + 1
            inputs.append(document[:-1])
            target = document[1:].clone()
            target[-1] = -100
            labels.append(target)
            positions.append(torch.arange(length))
        labels_T = torch.cat(labels)
        microbatches.append(
            TokenizedTrainingMicrobatch(
                input=torch.cat(inputs),
                labels=labels_T,
                positions=torch.cat(positions),
                padding_mask=torch.zeros(seq_len, dtype=torch.bool),
                loss_token_counts=(labels_T != -100).sum(),
                routing_token_counts=torch.zeros(1, dtype=torch.int64),
            )
        )
    return microbatches


def _full(tensor: torch.Tensor) -> torch.Tensor:
    """The whole tensor on CPU in fp32. Collective for a DTensor."""
    from torch.distributed.tensor import DTensor

    if isinstance(tensor, DTensor):
        tensor = tensor.full_tensor()
    return tensor.detach().to("cpu", torch.float32, copy=True)


def _digest(tensor: torch.Tensor) -> str:
    return hashlib.sha1(tensor.contiguous().numpy()).hexdigest()


def _nudge(model: torch.nn.Module, seed: int) -> None:
    """Move every weight by one ulp, up or down."""
    from torch.distributed.tensor import DTensor

    generator = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            if isinstance(param, DTensor):
                param = param.to_local()  # one rank, so it is the whole tensor
            up = torch.rand(param.shape, generator=generator, device="cuda") < 0.5
            toward = torch.where(up, torch.inf, -torch.inf).to(param.dtype)
            param.copy_(torch.nextafter(param, toward))


def _step_errors(
    before: torch.Tensor,
    grad: torch.Tensor,
    after: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    clip: float,
    adamw,
    dtype: torch.dtype,
    device: str,
) -> tuple[float, float, float]:
    """How far one parameter is from AdamW's first step on its own gradient.

    Returns the worst updated weight in ulps of ``dtype`` and the relative errors of
    the two moments.
    """
    beta1, beta2 = adamw.betas
    max_ulps = 0.0
    squares = torch.zeros(2, 2, dtype=torch.float64, device=device)
    # In chunks on the device: the E2B per-layer embedding table has 2e9 elements,
    # and torchrun leaves the worker one CPU thread.
    chunks = zip(
        *(t.flatten().split(2**26) for t in (before, grad, after, exp_avg, exp_avg_sq)),
        strict=True,
    )
    for chunk in chunks:
        start, g, new, mean, square = (t.to(device).double() for t in chunk)
        g = g * clip
        expected = start * (1 - adamw.lr * adamw.weight_decay)
        expected -= adamw.lr * g / (g.abs() + adamw.eps)
        # Spacing of the parameter's own dtype at each initial value, or at the
        # step size for weights smaller than the step.
        stored = start.to(dtype).abs().clamp(min=adamw.lr)
        ulp = torch.nextafter(stored, torch.full_like(stored, torch.inf)) - stored
        # torch.max keeps a NaN.
        error = ((new - expected).abs() / ulp.double()).max().item()
        max_ulps = max(error, max_ulps, key=lambda v: (v != v, v))
        wanted = ((1 - beta1) * g, (1 - beta2) * g.square())
        for i, (got, want) in enumerate(zip((mean, square), wanted)):
            squares[i, 0] += (got - want).square().sum()
            squares[i, 1] += want.square().sum()
    rel = (squares[:, 0] / squares[:, 1]).sqrt().tolist()
    return max_ulps, rel[0], rel[1]


def _check_optimizer(
    engine, model: torch.nn.Module, config, before: dict, grads: dict, grad_norm: float
) -> dict:
    """The optimizer step against AdamW's first step written out on whole tensors.

    The inputs are this run's own initial weights and gradients, so rounding in the
    backward cannot matter. Collective; only rank 0 gets numbers.
    """
    (adamw,) = config.optimizer.optimizers
    rank = torch.distributed.get_rank()
    states = {
        param: optimizer.state[param]
        for optimizer in engine.optim.optimizers.optimizers
        for group in optimizer.param_groups
        for param in group["params"]
    }
    report = {"update_ulps": {}, "exp_avg": {}, "exp_avg_sq": {}}
    if rank == 0:
        total = torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(g.double()) for g in grads.values()])
        ).item()
        report["grad_norm"] = abs(grad_norm - total) / total
        clip = min(1.0, config.max_norm / (total + 1e-6))
    for name, param in model.named_parameters():
        state = states[param]
        assert int(state["step"]) == 1, name
        after = _full(param)
        exp_avg = _full(state["exp_avg"])
        exp_avg_sq = _full(state["exp_avg_sq"])
        if rank != 0:
            continue
        tensors = (before[name], grads[name], after, exp_avg, exp_avg_sq)
        errors = _step_errors(*tensors, clip, adamw, param.dtype, "cuda")
        for key, error in zip(("update_ulps", "exp_avg", "exp_avg_sq"), errors):
            report[key][name] = error
    return report


def _run_worker(
    flavor: str,
    out: str,
    param_dtype: str | None,
    tp: int,
    nudge: int | None,
    step: bool,
) -> None:
    """One forward/backward and, if ``step``, optimizer step; rank 0 saves them."""
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed import utils as dist_utils
    from torchtitan.models.gemma4 import build_model_config
    from torchtitan.training_engine import TrainingEngine
    from torchtitan_recipes.models import gemma4

    hf_assets_path = str(WEIGHTS_DIR / _FLAVORS[flavor])
    cfg = getattr(gemma4, f"gemma4_{flavor}")(seq_len=SEQ_LEN)
    if tp > 1:
        # The sharding configs depend on the TP degree, so the model config is
        # rebuilt with it, as a TP recipe would.
        cfg.parallelism = ParallelismConfig(tensor_parallel_degree=tp)
        cfg.model = build_model_config(
            flavor,
            seq_len=SEQ_LEN,
            parallelism=cfg.parallelism,
            hf_assets_path=str(WEIGHTS_DIR / _FLAVORS[flavor]),
        )
    # The only change to the recipe: a nonzero learning rate on the first step.
    cfg.optim.lr_scheduler.warmup_steps = 0
    if param_dtype is not None:
        cfg.precision.param_dtype = param_dtype
    engine_config = TrainingEngine.Config(
        **{
            field.name: getattr(cfg, field.name)
            for field in dataclasses.fields(TrainingEngine.Config)
            if field.init
        }
    )
    engine = TrainingEngine(
        engine_config,
        model_config=cfg.model,
        precision=cfg.precision,
        max_num_documents=cfg.dataloader.max_num_documents,
        output_dir=f"{out}.dump",
    )
    engine.initialize(hf_assets_path=hf_assets_path)
    assert engine.load_checkpoint(), "HF weights were not loaded"

    rank = torch.distributed.get_rank()
    world = torch.distributed.get_world_size()
    model = engine.model_parts[0]
    if nudge is not None:
        assert world == 1, "parameters are sharded with more ranks"
        _nudge(model, nudge)

    # What the kernels actually see inside the forward.
    seen: dict[str, str] = {}
    first_wq = model.layers["0"].attention.qkv_linear.wq
    first_wq.register_forward_pre_hook(
        lambda module, args: seen.update(
            weight_dtype=str(module.weight.dtype), input_dtype=str(args[0].dtype)
        )
    )

    microbatches = _microbatches(hf_assets_path, SEQ_LEN)
    global_tokens = sum(int(m.loss_token_counts) for m in microbatches)
    context = engine.parallelism_context
    dp_mesh = context.get_optional_mesh("dp")
    dp_rank, dp_size = (
        (0, 1) if dp_mesh is None else (dp_mesh.get_local_rank(), dp_mesh.size())
    )
    assert dp_size == world // tp
    local = microbatches[dp_rank::dp_size]
    # Whole copies stay on rank 0 only: 31B is over 100 GiB per copy.
    before, initial = {}, {}
    for name, param in model.named_parameters():
        full = _full(param)
        if rank == 0:
            before[name], initial[name] = full, _digest(full)

    result = engine.forward_backward(
        microbatch_groups=[[microbatch] for microbatch in local],
        global_loss_token_counts=global_tokens,
        global_routing_token_counts=torch.zeros(1, dtype=torch.int64),
    )
    loss = dist_utils.dist_sum_tensor(
        result.loss.detach().clone(), context.get_optional_mesh("loss")
    )

    # Before the optimizer step, which clips the gradients in place.
    grads = {}
    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} has no gradient"
        full = _full(param.grad)
        if rank == 0:
            grads[name] = full
    if step:
        grad_norm = float(engine.optim_step())
        optim = _check_optimizer(engine, model, cfg.optim, before, grads, grad_norm)
    else:
        assert world == 1
        norms = [torch.linalg.vector_norm(g.double()) for g in grads.values()]
        grad_norm = torch.linalg.vector_norm(torch.stack(norms)).item()
        optim = None

    if rank == 0:
        input_ids = torch.cat([m.input for m in microbatches]).unique()
        absent = torch.ones(grads["tok_embeddings.weight"].shape[0], dtype=torch.bool)
        absent[input_ids] = False
        inner = {
            type(layer.attention.inner_attention).__name__
            for layer in model.layers.values()
        }
        torch.save(
            {
                "loss": loss.item(),
                "grad_norm": grad_norm,
                "grads": grads,
                "optim": optim,
                "initial": initial,
                # Rows of tokens not in the batch only get gradient through the
                # tied lm_head.
                "tied_head_grad_norm": grads["tok_embeddings.weight"][absent]
                .norm()
                .item(),
                "seen": seen,
                "inner_attention": sorted(inner),
                "world_size": world,
                "remat": type(cfg.activation_remat).__name__,
            },
            out,
        )
    engine.close()


def _launch(
    flavor: str,
    num_gpus: int,
    out: Path,
    devices: str,
    *,
    param_dtype: str | None = None,
    tp: int = 1,
    nudge: int | None = None,
    seq_len: int = SEQ_LEN,
    step: bool = True,
) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(Path(__file__).parents[5]), env.get("PYTHONPATH")])
    )
    env.update(HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    env["GEMMA4_PARITY_SEQ_LEN"] = str(seq_len)
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    command += [f"--nproc-per-node={num_gpus}", __file__]
    command += ["--flavor", flavor, "--out", str(out), "--tp", str(tp)]
    if param_dtype is not None:
        command += ["--param-dtype", param_dtype]
    if nudge is not None:
        command += ["--nudge", str(nudge)]
    if not step:
        command.append("--no-step")
    subprocess.run(command, env=env, check=True, timeout=4 * 3600)


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    reference = b.double().norm().item()
    difference = (a.double() - b.double()).norm().item()
    if reference == 0.0:
        return 0.0 if difference == 0.0 else float("inf")
    return difference / reference


def _compare(run: dict, reference: dict) -> dict:
    assert run["grads"].keys() == reference["grads"].keys()
    report = {
        "loss": abs(run["loss"] - reference["loss"]) / abs(reference["loss"]),
        "grad_norm": abs(run["grad_norm"] - reference["grad_norm"])
        / reference["grad_norm"],
    }
    report["grads"] = {
        name: _relative(run["grads"][name], value)
        for name, value in reference["grads"].items()
    }
    return report


def _summary(label: str, report: dict) -> None:
    print(f"{label}: loss rel {report['loss']:.2e}, ", end="")
    print(f"grad norm rel {report['grad_norm']:.2e}")
    _print_worst("grads", report["grads"])


def _gradient_failures(report: dict, spread: dict) -> dict[str, float]:
    """The parameters whose gradient differs by more than rounding explains."""
    # "not <=" so that NaN fails.
    return {
        name: value
        for name, value in report["grads"].items()
        if not value <= max(_SPREAD_FACTOR * spread["grads"][name], _GRAD_FLOOR)
    }


def _print_worst(label: str, errors: dict[str, float]) -> None:
    values = sorted(errors.items(), key=lambda item: -item[1])
    median = values[len(values) // 2][1]
    worst = ", ".join(f"{name} {value:.2e}" for name, value in values[:3])
    print(f"  {label}: {len(values)} params, median {median:.2e}, worst {worst}")


def _assert_optimizer_step(label: str, report: dict) -> None:
    print(f"{label} optimizer step: grad norm rel {report['grad_norm']:.2e}")
    for key in ("update_ulps", "exp_avg", "exp_avg_sq"):
        _print_worst(key, report[key])
    assert report["grad_norm"] <= _OPTIM_REL, report["grad_norm"]
    limits = {
        "update_ulps": _UPDATE_ULPS,
        "exp_avg": _OPTIM_REL,
        "exp_avg_sq": _OPTIM_REL,
    }
    for key, limit in limits.items():
        # "not <=" so that NaN fails.
        bad = {n: v for n, v in report[key].items() if not v <= limit}
        assert not bad, f"{len(bad)} {key} off: {dict(list(bad.items())[:8])}"


def _fake_run(grads: dict) -> dict:
    return {"loss": 1.0, "grad_norm": 1.0, "grads": grads}


def test_gradient_rule_passes_rounding_and_fails_broken_gradients():
    generator = torch.Generator().manual_seed(0)
    reference = {
        name: torch.randn(4096, generator=generator) for name in ("quiet", "noisy")
    }

    def shifted(name: str, amount: float) -> dict:
        """The reference with one gradient moved by ``amount`` relative to it."""
        noise = torch.randn(4096, generator=generator)
        noise *= amount * reference[name].norm() / noise.norm()
        return dict(reference, **{name: reference[name] + noise})

    def failures(grads: dict) -> list[str]:
        report = _compare(_fake_run(grads), _fake_run(reference))
        return list(_gradient_failures(report, spread))

    # Several rounding-only runs; the worst of them sets the limit per parameter.
    nudges = [shifted("noisy", amount) for amount in (1e-3, 2.6e-3, 2e-3)]
    spread = {
        "grads": {
            name: max(_relative(n[name], reference[name]) for n in nudges)
            for name in reference
        }
    }

    # Above every nudge run, as correct TP gradients can be (12B K norm: 1.8 times).
    assert failures(shifted("noisy", 4.75e-3)) == []
    # A near-zero element that rounds to the other sign is no difference.
    flipped = reference["quiet"].clone()
    flipped[0], reference["quiet"][0] = -1e-9, 1e-9
    assert failures(dict(reference, quiet=flipped)) == []

    assert failures(shifted("noisy", 2e-2)) == ["noisy"]
    assert failures(shifted("quiet", 2e-3)) == ["quiet"]
    for name, grad in reference.items():
        for broken in (
            torch.zeros_like(grad),
            -grad,
            grad / 2,  # e.g. an unreduced or doubly averaged gradient
            grad * 1.02,
            grad.roll(1),
            torch.full_like(grad, float("nan")),
        ):
            assert failures(dict(reference, **{name: broken})) == [name]


def test_optimizer_rule_fails_broken_steps():
    """``_step_errors`` against ``torch.optim.AdamW`` as the correct step."""
    adamw = argparse.Namespace(lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    generator = torch.Generator().manual_seed(0)
    before = torch.randn(4096, generator=generator)
    grad = torch.randn(4096, generator=generator) * 1e-2
    # Near-zero gradients, whose step depends entirely on their sign.
    grad[:2] = torch.tensor([1e-9, -1e-9])

    def step(g: torch.Tensor, clip: float = 1.0, **overrides) -> tuple:
        param = torch.nn.Parameter(before.clone())
        kwargs = {**vars(adamw), **overrides}
        optimizer = torch.optim.AdamW([param], **kwargs)
        param.grad = g * clip
        optimizer.step()
        state = optimizer.state[param]
        return param.detach(), state["exp_avg"], state["exp_avg_sq"]

    def passes(result: tuple, clip: float = 1.0) -> list[bool]:
        errors = _step_errors(before, grad, *result, clip, adamw, torch.float32, "cpu")
        limits = (_UPDATE_ULPS, _OPTIM_REL, _OPTIM_REL)
        return [error <= limit for error, limit in zip(errors, limits)]

    correct = [True, True, True]
    assert passes(step(grad)) == correct
    assert passes(step(grad, clip=0.5), clip=0.5) == correct
    # A run is held to its own gradient, so another rounding of it passes too.
    other = grad.clone()
    other[:2] = -other[:2]
    grad, other = other, grad
    assert passes(step(grad)) == correct
    grad = other

    assert passes(step(-grad)) != correct
    assert passes(step(grad, clip=0.5)) != correct
    assert not passes(step(grad, weight_decay=0.0))[0]
    assert not passes(step(grad, lr=2e-3))[0]
    assert not passes(step(grad.roll(1)))[0]
    assert not passes((before, *step(grad)[1:]))[0]
    assert passes(step(grad, betas=(0.8, 0.95)))[1] is False
    assert passes(step(grad, betas=(0.9, 0.99)))[2] is False


def _hf_grads(flavor: str) -> dict[str, torch.Tensor]:
    """fp32 HF gradients of the same global loss, under torchtitan names."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, Gemma4ForCausalLM

    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.gemma4 import build_model_config, Gemma4Model

    path = WEIGHTS_DIR / _FLAVORS[flavor]
    # The text model only: the checkpoint's other towers are not needed.
    hf_prefix, prefix = "model.language_model.", "model."
    state = {
        key.replace(hf_prefix, prefix): value.float()
        for file in path.glob("*.safetensors")
        for key, value in load_file(file).items()
        if key.startswith(hf_prefix)
    }
    config = AutoConfig.from_pretrained(path).text_config
    # Built on the CPU like from_pretrained: the GPU's pow rounds RoPE inv_freq
    # differently.
    model = Gemma4ForCausalLM._from_config(
        config, dtype=torch.float32, attn_implementation="sdpa"
    )
    # KV-shared layers have unused k/v weights in the release.
    missing = model.load_state_dict(state, strict=False).missing_keys
    assert set(missing) <= {"lm_head.weight"}, missing
    model.tie_weights()
    model.cuda().train()

    microbatches = _microbatches(str(path), SEQ_LEN)
    global_tokens = sum(int(m.loss_token_counts) for m in microbatches)
    for microbatch in microbatches:
        # One document at a time, which needs no packing mask.
        starts = (microbatch.positions == 0).nonzero().flatten().tolist()
        for start, end in zip(starts, starts[1:] + [SEQ_LEN]):
            logits = model(
                input_ids=microbatch.input[start:end][None].cuda(), use_cache=False
            ).logits[0]
            loss = torch.nn.functional.cross_entropy(
                logits.float(),
                microbatch.labels[start:end].cuda(),
                reduction="sum",
            )
            (loss / global_tokens).backward()

    grads = {
        name.replace(prefix, hf_prefix, 1): param.grad.cpu()
        for name, param in model.named_parameters()
        if param.grad is not None and name.startswith(prefix)
    }
    model_config = build_model_config(
        flavor,
        parallelism=ParallelismConfig(),
        seq_len=SEQ_LEN,
        hf_assets_path=str(WEIGHTS_DIR / _FLAVORS[flavor]),
    )
    return Gemma4Model.state_dict_adapter_cls(model_config, str(path)).from_hf(grads)


def test_e2b_kv_producer_grads_match_hf(tmp_path):
    if not (WEIGHTS_DIR / _FLAVORS["e2b"]).is_dir():
        pytest.skip(f"no weights in {WEIGHTS_DIR}")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")

    out = tmp_path / "e2b_fp32.pt"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    _launch("e2b", 1, out, visible.split(",")[0], param_dtype="float32")
    grads = torch.load(out)["grads"]
    # In its own process: HF built here would keep GPU memory for the rest of the
    # file and leave the large 1-GPU references short.
    hf_out = tmp_path / "e2b_hf.pt"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible.split(",")[0])
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(Path(__file__).parents[5]), env.get("PYTHONPATH")])
    )
    env.update(HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, __file__, "--flavor", "e2b", "--out", str(hf_out)]
    subprocess.run(command + ["--hf-grads"], env=env, check=True, timeout=4 * 3600)
    hf = torch.load(hf_out)

    # Layers 13 and 14 store the K/V that layers 15-34 reuse. Measured: about
    # 2e-4 here, above 0.8 when the reusing layers' K/V are detached.
    errors = {
        name: _relative(grads[name], hf[name])
        for i in (13, 14)
        for name in (
            f"layers.{i}.attention.qkv_linear.wk.weight",
            f"layers.{i}.attention.qkv_linear.wv.weight",
        )
    }
    print(errors)
    assert max(errors.values()) < 1e-2, errors


def _devices() -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        return visible.split(",")
    return [str(i) for i in range(torch.cuda.device_count())]


def _remove(path: Path) -> None:
    if "GEMMA4_PARITY_DIR" not in os.environ:
        path.unlink(missing_ok=True)
        shutil.rmtree(f"{path}.dump", ignore_errors=True)


def _nudge_spread(
    flavor: str, paths: list[Path], reference: dict, kwargs: dict
) -> dict:
    """Per parameter and for the loss, the largest difference of any nudge run."""
    devices = queue.Queue()
    for device in _devices():
        devices.put(device)

    def run(seed: int) -> None:
        device = devices.get()
        try:
            _launch(flavor, 1, paths[seed], device, nudge=seed, **kwargs)
        finally:
            devices.put(device)

    with ThreadPoolExecutor(min(len(_devices()), len(paths))) as pool:
        list(pool.map(run, range(len(paths))))

    reports = []
    for path in paths:
        reports.append(_compare(torch.load(path, mmap=True), reference))
        _remove(path)
    spread = {key: max(r[key] for r in reports) for key in ("loss", "grad_norm")}
    spread["grads"] = {
        name: max(r["grads"][name] for r in reports) for name in reference["grads"]
    }
    return spread


@pytest.fixture(scope="module")
def one_gpu(request, tmp_path_factory):
    """``(flavor, out_dir, reference, spread)`` from the 1-GPU runs of one flavor."""
    flavor, mode = request.param
    if not (WEIGHTS_DIR / _FLAVORS[flavor]).is_dir():
        pytest.skip(f"no weights in {WEIGHTS_DIR}")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    out_dir = Path(
        os.environ.get("GEMMA4_PARITY_DIR") or tmp_path_factory.mktemp(flavor)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    # The workers need the whole GPU: this process must not be holding any of it.
    held = torch.cuda.memory_reserved()
    assert held < 2**30, f"the test process holds {held / 2**30:.0f} GiB of GPU memory"
    tp_mode = mode == "tp"
    kwargs = {"param_dtype": "float32", "seq_len": _TP_SEQ_LEN} if tp_mode else {}
    names = [f"nudge{i}" for i in range(_NUDGE_SEEDS)] if tp_mode else ["repeat"]
    path = out_dir / f"{flavor}_{mode}_one.pt"
    step = tp_mode or flavor not in _NO_STEP_ON_1GPU
    others = [out_dir / f"{flavor}_{mode}_{name}.pt" for name in names]
    try:
        _launch(flavor, 1, path, _devices()[0], step=step, **kwargs)
        reference = torch.load(path, mmap=True)
        if step:
            _assert_optimizer_step(f"{flavor} 1 GPU", reference["optim"])
        if tp_mode:
            spread = _nudge_spread(flavor, others, reference, kwargs)
            _summary(f"{flavor} 1 GPU, worst of {_NUDGE_SEEDS} 1-ulp nudges", spread)
        else:
            _launch(flavor, 1, others[0], _devices()[0], step=step, **kwargs)
            spread = _compare(torch.load(others[0], mmap=True), reference)
            _summary(f"{flavor} 1 GPU repeat", spread)
        yield flavor, out_dir, reference, spread
    finally:
        for p in [path, *others]:
            _remove(p)


def _check_against_1gpu(one_gpu, label: str, num_gpus: int, **kwargs) -> None:
    devices = _devices()
    if len(devices) < num_gpus:
        pytest.skip(f"needs {num_gpus} GPUs")
    flavor, out_dir, reference, spread = one_gpu
    path = out_dir / f"{flavor}_{label}.pt"
    try:
        _launch(flavor, num_gpus, path, ",".join(devices[:num_gpus]), **kwargs)
        run = torch.load(path, mmap=True)
        report = _compare(run, reference)
        _summary(f"{flavor} {label} vs 1 GPU", report)
        for result in (reference, run):
            print(
                f"  world {result['world_size']}: loss {result['loss']:.6f}, grad "
                f"norm {result['grad_norm']:.4f}, tied head grad "
                f"{result['tied_head_grad_norm']:.3e}, {result['seen']}, "
                f"{result['inner_attention']}, {result['remat']}"
            )

        moved = [
            name
            for name, digest in reference["initial"].items()
            if run["initial"][name] != digest
        ]
        assert not moved, f"{len(moved)} initial weights differ: {moved[:8]}"
        assert reference["tied_head_grad_norm"] > 0
        assert run["tied_head_grad_norm"] > 0
        zero = [name for name, g in reference["grads"].items() if not g.any()]
        assert not zero, f"zero gradients: {zero}"
        assert report["loss"] <= max(_SPREAD_FACTOR * spread["loss"], _LOSS_FLOOR)
        bad = _gradient_failures(report, spread)
        assert not bad, f"{len(bad)} grads differ: {dict(list(bad.items())[:8])}"
        _assert_optimizer_step(f"{flavor} {label}", run["optim"])
    finally:
        _remove(path)


@pytest.mark.parametrize(
    "one_gpu",
    [(flavor, "recipe") for flavor in _FLAVORS],
    indirect=True,
    ids=list(_FLAVORS),
)
@pytest.mark.multi_gpu
def test_fsdp_8gpu_matches_1gpu(one_gpu):
    _check_against_1gpu(one_gpu, "fsdp8", NUM_MICROBATCHES)


@pytest.mark.parametrize("layout", list(_TP_LAYOUTS))
@pytest.mark.parametrize(
    "one_gpu",
    [(flavor, "tp") for flavor in _TP_FLAVORS],
    indirect=True,
    ids=_TP_FLAVORS,
)
@pytest.mark.multi_gpu
def test_tp_matches_1gpu(one_gpu, layout):
    num_gpus, tp = _TP_LAYOUTS[layout]
    _check_against_1gpu(
        one_gpu,
        layout,
        num_gpus,
        tp=tp,
        param_dtype="float32",
        seq_len=_TP_SEQ_LEN,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flavor", choices=list(_FLAVORS), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--param-dtype")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--nudge", type=int)
    parser.add_argument("--no-step", dest="step", action="store_false")
    parser.add_argument("--hf-grads", action="store_true")
    args = parser.parse_args()
    if args.hf_grads:
        torch.save(_hf_grads(args.flavor), args.out)
    else:
        _run_worker(
            args.flavor, args.out, args.param_dtype, args.tp, args.nudge, args.step
        )
