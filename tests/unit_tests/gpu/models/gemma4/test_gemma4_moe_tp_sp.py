# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The tiny Gemma 4 MoE with TP=2 and sequence parallelism matches 1 GPU.

One fp32 forward/backward of ``gemma4_debugmodel_moe`` through ``TrainingEngine``,
no real weights. Loss and every parameter gradient are compared. Needs 2 GPUs.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).parents[5]
SEQ_LEN = 256
NUM_MICROBATCHES = 2
VOCAB = 2048
# TP sums partial matmul results across ranks, so it rounds differently. Measured
# worst per-parameter relative difference of a correct run: about 2e-5.
_GRAD_REL = 1e-4
_LOSS_REL = 1e-5


def _init_weights(model: torch.nn.Module) -> None:
    """The same whole weights on every layout, seeded by the parameter name."""
    from torch.distributed.tensor import distribute_tensor, DTensor

    for name, param in model.named_parameters():
        seed = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)
        value = torch.randn(param.shape, generator=torch.Generator().manual_seed(seed))
        value *= 0.2
        if param.dim() == 1:
            value += 1.0
        if name.endswith("moe.gate.weight"):
            # Spread the router scores so rounding cannot change the chosen experts.
            value *= 10
        value = value.to(param.dtype).cuda()
        if isinstance(param, DTensor):
            value = distribute_tensor(value, param.device_mesh, param.placements)
            param.to_local().copy_(value.to_local())
        else:
            param.copy_(value)


def _microbatches():
    """Several documents per microbatch, identical in every process."""
    from torchtitan.components.data.types import TokenizedTrainingMicrobatch

    generator = torch.Generator().manual_seed(1)
    lengths = [SEQ_LEN // 2, SEQ_LEN // 3]
    lengths.append(SEQ_LEN - sum(lengths))
    microbatches = []
    for _ in range(NUM_MICROBATCHES):
        inputs, labels, positions = [], [], []
        for length in lengths:
            document = torch.randint(3, VOCAB, (length + 1,), generator=generator)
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
                padding_mask=torch.zeros(SEQ_LEN, dtype=torch.bool),
                loss_token_counts=(labels_T != -100).sum(),
                routing_token_counts=torch.zeros(1, dtype=torch.int64),
            )
        )
    return microbatches


def _full(tensor: torch.Tensor) -> torch.Tensor:
    """The whole tensor on CPU. Collective for a DTensor."""
    from torch.distributed.tensor import DTensor

    if isinstance(tensor, DTensor):
        tensor = tensor.full_tensor()
    return tensor.detach().to("cpu", copy=True)


def _run_worker(out: str, tp: int) -> None:
    """One forward/backward; rank 0 saves the loss and the whole gradients."""
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed import utils as dist_utils
    from torchtitan.models.gemma4 import build_model_config
    from torchtitan.training_engine import TrainingEngine
    from torchtitan_recipes.tests.models.gemma4 import gemma4_debugmodel_moe

    cfg = gemma4_debugmodel_moe(seq_len=SEQ_LEN)
    if tp > 1:
        cfg.parallelism = ParallelismConfig(
            tensor_parallel_degree=tp, enable_sequence_parallel=True
        )
        cfg.model = build_model_config(
            "debugmodel_moe", seq_len=SEQ_LEN, parallelism=cfg.parallelism
        )
    cfg.precision.param_dtype = "float32"
    cfg.training.num_tokens_per_microbatch_per_dp_rank = SEQ_LEN
    engine = TrainingEngine(
        TrainingEngine.Config(
            **{
                field.name: getattr(cfg, field.name)
                for field in dataclasses.fields(TrainingEngine.Config)
                if field.init
            }
        ),
        model_config=cfg.model,
        precision=cfg.precision,
        max_num_documents=cfg.dataloader.max_num_documents,
        output_dir=f"{out}.dump",
    )
    engine.initialize(hf_assets_path=str(REPO / "tests/assets/tokenizer"))
    model = engine.model_parts[0]
    with torch.no_grad():
        _init_weights(model)

    microbatches = _microbatches()
    context = engine.parallelism_context
    result = engine.forward_backward(
        microbatch_groups=[[microbatch] for microbatch in microbatches],
        global_loss_token_counts=sum(int(m.loss_token_counts) for m in microbatches),
        global_routing_token_counts=torch.zeros(1, dtype=torch.int64),
    )
    loss = dist_utils.dist_sum_tensor(
        result.loss.detach().clone(), context.get_optional_mesh("loss")
    )
    grads = {}
    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} has no gradient"
        grads[name] = _full(param.grad)
    if torch.distributed.get_rank() == 0:
        torch.save({"loss": loss.item(), "grads": grads}, out)
    engine.close()


def _launch(out: Path, tp: int, devices: list[str]) -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(devices[:tp]))
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO), env.get("PYTHONPATH")])
    )
    env.update(HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    command += [f"--nproc-per-node={tp}", __file__, "--out", str(out), "--tp", str(tp)]
    subprocess.run(command, env=env, check=True, timeout=1800)
    return torch.load(out)


@pytest.mark.multi_gpu
def test_moe_tp2_sp_grads_match_1gpu(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else ["0", "1"]

    reference = _launch(tmp_path / "one.pt", 1, devices)
    run = _launch(tmp_path / "tp2.pt", 2, devices)

    loss_error = abs(run["loss"] - reference["loss"]) / abs(reference["loss"])
    assert run["grads"].keys() == reference["grads"].keys()
    errors = {}
    for name, grad in reference["grads"].items():
        norm = grad.double().norm()
        assert norm > 0, f"{name} has a zero gradient, so nothing is compared"
        errors[name] = ((run["grads"][name].double() - grad.double()).norm() / norm).item()

    worst = sorted(errors.items(), key=lambda item: -item[1])
    print(f"loss rel {loss_error:.2e}, worst grads {worst[:3]}")
    assert loss_error <= _LOSS_REL, loss_error
    # "not <=" so that NaN fails.
    bad = {name: error for name, error in worst if not error <= _GRAD_REL}
    assert not bad, f"{len(bad)}/{len(errors)} gradients off: {list(bad.items())[:8]}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--tp", type=int, required=True)
    args = parser.parse_args()
    _run_worker(args.out, args.tp)
