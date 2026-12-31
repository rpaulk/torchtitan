# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""One training step of the recipe against facebookresearch/vjepa2 on the released weights.

Both sides get the same weights, clips and masks: loss, every gradient, and the
parameters and teacher after one AdamW step and teacher update. Ours runs the
trainer under FSDP; the reference modules run unsharded on rank 0, one rank's
batch after another, with gradients averaged as DDP does.

    VJEPA2_SRC=... VJEPA_DATA_DIR=... VJEPA_INIT_CKPT=... \\
    torchrun --nproc_per_node=N -m scripts.vjepa.parity_meta original/model.pth [batch_size]
"""

import os
import sys
import types

import torch
import torch.distributed as dist
import torch.nn.functional as F
from scripts.vjepa.convert import from_meta
from torchtitan_recipes.models.vjepa import vjepa2_vitl_continued


def build_reference(checkpoint, device, remat_on):
    sys.path.insert(0, os.environ["VJEPA2_SRC"])
    # The reference imports drop_path from timm only, and never calls it at rate 0.
    for name in ("timm", "timm.models", "timm.models.layers"):
        sys.modules.setdefault(name, types.ModuleType(name))
    # pyrefly: ignore [missing-attribute]
    sys.modules["timm.models.layers"].drop_path = None
    # pyrefly: ignore [missing-import]
    from src.models import predictor as vit_pred, vision_transformer as video_vit

    def encoder():
        return video_vit.vit_large(
            img_size=256,
            patch_size=16,
            num_frames=16,
            tubelet_size=2,
            uniform_power=True,
            use_sdpa=True,
            use_rope=True,
            use_activation_checkpointing=remat_on,
        )

    predictor = vit_pred.vit_predictor(
        img_size=256,
        patch_size=16,
        num_frames=16,
        tubelet_size=2,
        embed_dim=1024,
        predictor_embed_dim=384,
        depth=12,
        num_heads=12,
        use_mask_tokens=True,
        num_mask_tokens=10,
        uniform_power=True,
        use_rope=True,
        use_sdpa=True,
        use_activation_checkpointing=remat_on,
    )
    modules = {
        "encoder": encoder(),
        "predictor": predictor,
        "target_encoder": encoder(),
    }
    for name, module in modules.items():
        state = {
            k.replace("module.", "").replace("backbone.", ""): v
            for k, v in checkpoint[name].items()
        }
        missing, unexpected = module.load_state_dict(state, strict=False)
        assert not missing and all("pos_embed" in k for k in unexpected)
        module.to(device)
    modules["target_encoder"].requires_grad_(False)
    return modules


def as_ours(modules, value):
    """Reference tensors (``value(parameter)``) under this model's names."""
    return from_meta(
        {
            name: {k: value(p) for k, p in module.named_parameters()}
            for name, module in modules.items()
        }
    )


def compare(label, ours, reference):
    """Worst relative L2 error over all tensors, and the global one."""
    worst, worst_name, diff_sq, ref_sq, exact = 0.0, "", 0.0, 0.0, 0
    for name, expected in reference.items():
        actual = ours[name].double()
        expected = expected.double()
        diff = (actual - expected).norm().item()
        norm = expected.norm().item()
        diff_sq += diff**2
        ref_sq += norm**2
        exact += diff == 0.0
        relative = diff / norm if norm else diff
        if relative >= worst:
            worst, worst_name = relative, name
    print(
        f"{label}: {len(reference)} tensors, {exact} bitwise equal, global relative "
        f"L2 {diff_sq**0.5 / ref_sq**0.5:.3e}, worst {worst:.3e} ({worst_name})"
    )


def main():
    checkpoint_path = sys.argv[1]
    batch_size = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    config = vjepa2_vitl_continued()
    # To isolate a difference: PARITY_DTYPE=float32, PARITY_REMAT=0.
    dtype_name = os.environ.get("PARITY_DTYPE", "bfloat16")
    remat_on = os.environ.get("PARITY_REMAT", "1") == "1"
    # pyrefly: ignore [missing-attribute]
    config.model.compute_dtype = dtype_name
    if not remat_on:
        config.activation_remat = None
    config.training.num_tokens_per_microbatch_per_dp_rank = batch_size * 2048
    config.training.steps = 1
    # pyrefly: ignore [missing-attribute]
    config.checkpointer.interval = 10**9
    config.dump_folder = os.environ.get("VJEPA_PARITY_DIR", "vjepa_parity")
    # pyrefly: ignore [missing-attribute]
    config.checkpointer.folder = "parity_checkpoints"
    config.__post_init__()
    trainer = config.build()
    engine = trainer.engine
    assert not engine.load_checkpoint() or engine.num_completed_steps == 0
    model = engine.model_parts[0]
    rank, world = dist.get_rank(), dist.get_world_size()

    microbatch = trainer.dataloader.batch(0)
    batches = [None] * world
    dist.all_gather_object(batches, microbatch)

    def gather(named):
        return {name: t.full_tensor().detach().cpu() for name, t in named}

    initial = gather(model.named_parameters())
    result = engine.forward_backward(
        microbatch_groups=[[microbatch]],
        global_loss_token_counts=torch.tensor(batch_size * world),
        global_routing_token_counts=microbatch.routing_token_counts,
    )
    loss = result.loss.clone()
    dist.all_reduce(loss)
    grads = gather(
        (name, p.grad) for name, p in model.named_parameters() if p.requires_grad
    )
    grad_norm = engine.optim_step().item()
    updated = gather(model.named_parameters())

    if rank == 0:
        device = torch.device("cuda")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        modules = build_reference(checkpoint, device, remat_on)
        expected_initial = as_ours(modules, lambda p: p.detach().cpu())
        compare("initial weights", initial, expected_initial)
        encoder, predictor, teacher = (
            modules[n] for n in ("encoder", "predictor", "target_encoder")
        )
        reference_loss = 0.0
        for batch in batches:
            # pyrefly: ignore [missing-attribute]
            clips = batch.input.to(device)
            # pyrefly: ignore [missing-attribute]
            masks_enc = [m.to(device) for m in batch.masks_enc]
            # pyrefly: ignore [missing-attribute]
            masks_pred = [m.to(device) for m in batch.masks_pred]
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=dtype_name == "bfloat16"
            ):
                with torch.no_grad():
                    h = teacher(clips)
                    h = F.layer_norm(h, (h.size(-1),))
                part = 0
                # pyrefly: ignore [bad-assignment]
                for enc, pred in zip(masks_enc, masks_pred):
                    z = predictor(encoder(clips, masks=enc), enc, pred, mask_index=0)
                    target = torch.gather(h, 1, pred.unsqueeze(-1).repeat(1, 1, 1024))
                    part = part + torch.mean(torch.abs(z - target) ** 1.0) / 1.0
                part = part / len(masks_enc) / world
            # pyrefly: ignore [missing-attribute]
            part.backward()
            # pyrefly: ignore [missing-attribute]
            reference_loss += part.item()

        print(
            f"loss: ours {loss.item():.9f}, reference {reference_loss:.9f}, "
            f"difference {abs(loss.item() - reference_loss):.3e} "
            f"(world size {world}, {batch_size} clips per rank, {dtype_name}, "
            f"remat {remat_on})"
        )
        reference_grads = from_meta(
            {
                name: {
                    k: (p.grad if p.grad is not None else torch.zeros_like(p)).cpu()
                    for k, p in module.named_parameters()
                }
                for name, module in modules.items()
                if name != "target_encoder"
            }
            | {"target_encoder": {}}
        )
        compare("gradients", grads, reference_grads)

        # AdamW, parameter groups, first LR and teacher update of train.py.
        decay, plain = [], []
        for module in (encoder, predictor):
            for name, p in module.named_parameters():
                (plain if "bias" in name or p.ndim == 1 else decay).append(p)
        lr = 1e-4 + 1 / 12_000 * (5.25e-4 - 1e-4)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.04},
                {"params": plain, "weight_decay": 0},
            ],
            lr=lr,
            foreach=True,  # what AdamW picks by default here
        )
        reference_norm = torch.nn.utils.get_total_norm(
            [p.grad for p in decay + plain if p.grad is not None]
        ).item()
        optimizer.step()
        with torch.no_grad():
            momentum = 0.99925
            for q, k in zip(encoder.parameters(), teacher.parameters()):
                k.mul_(momentum).add_(q, alpha=1 - momentum)
        print(f"grad norm: ours {grad_norm:.6f}, reference {reference_norm:.6f}")
        expected = as_ours(modules, lambda p: p.detach().cpu())
        for prefix in ("encoder.", "predictor.", "target_encoder."):
            compare(
                f"{prefix} update (new - initial)",
                {
                    k: v.double() - initial[k]
                    for k, v in updated.items()
                    if k.startswith(prefix)
                },
                {
                    k: v.double() - expected_initial[k]
                    for k, v in expected.items()
                    if k.startswith(prefix)
                },
            )
        compare("weights after the step", updated, expected)

    dist.barrier()
    trainer.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
