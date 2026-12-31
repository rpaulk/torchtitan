## Summary (human-written)
<!-- Write this yourself, not with an AI tool. 2-5 sentences: the problem, why
     this approach, and what you checked yourself. -->

## Why
torchtitan has no Gemma 4. The released family (E2B, E4B, 12B, 26B-A4B, 31B, base and `-it`) mixes
features no existing model has together: sliding and global layers with different head dims (256 / 512),
cross-layer KV sharing, K-as-V, per-layer embeddings (PLE), a dense-plus-MoE block, final logit
soft-capping, and vision/audio encoders that differ by size. This PR adds it as a native model that loads
the HF checkpoints and trains text and multimodal.

**Example.**
```bash
# Train 12B from the released weights (./assets/hf/gemma-4-12B)
MODULE=torchtitan_recipes.models.gemma4 CONFIG=gemma4_12b ./run_train.sh

# HF numerics check on a released checkpoint
python -m scripts.checkpoint_conversion.numerical_tests_gemma4 \
  --hf_model_path ./assets/hf/gemma-4-E2B --model_flavor e2b --device cpu
```

## What changed
- `torchtitan/models/gemma4/` (new): text decoder (`model.py`, `moe.py`, `ple.py`), flavors with the
  five released sizes hard-coded, state dict adapters (text, multimodal), vision encoder, 12B patch
  embedder, audio encoder, multimodal model with FLOPs estimators, remat containers and `preprocess_inputs`.
- Reuse of `models/common`: `Decoder`, `CosSinRoPE`, `RoutedExperts`/`GroupedLinear`, `MultimodalModel`,
  `FlexInnerAttention`/`SlidingWindowFlexInnerAttention`, common `Conv1d`/`Conv2d`/`LayerNorm`, the base
  adapter's fused-linear helpers for `w13`, and the decoder sharding helpers.
- `torchtitan/models/gemma4/torch_fixes.py`: works around a PyTorch bug where HF safetensors
  consolidation writes zeros for 0-dim tensors (the encoders' activation clip ranges), pytorch/pytorch#199895,
  fixed by pytorch/pytorch#199898. Applied on import; delete once torchtitan requires a torch with the fix.
- `scripts/checkpoint_conversion/gemma4_add_towers.py`: adds the released vision/audio weights to the HF
  export of a text-only run. `numerical_tests_gemma4.py`: HF vs torchtitan logits.
- Recipes in `torchtitan_recipes/models/gemma4.py` (10) and `torchtitan_recipes/tests/models/gemma4.py`.
- Tests under `tests/unit_tests/{cpu,gpu}/models/gemma4/`, `tests/unit_tests/cpu/recipes/test_gemma4.py`,
  two integration entries in `tests/integration_tests/models.py`.
- No shared torchtitan code changes (only a row in `torchtitan_recipes/README.md`).

## Alternatives considered
- Shared `models/common/vision_encoder.py` blocks for the vision tower: they lack Gemma's sandwich norms,
  QK/V norms, clipped linears and padded masking; extending them would change shared numerics.
- `nn.RMSNorm`: its GPU kernel rounds bf16 differently from HF's fp32 formula; `Gemma4RMSNorm` keeps parity.
- Reading sizes from `config.json` at build time: breaks `build_model_config(flavor, *, parallelism=...)`
  callers such as the conversion scripts; the sizes are hard-coded and a test checks them against the
  released configs.
- Fixing the scalar bug in torchtitan's checkpointer: would change shared code for one model; kept
  model-local until the torch fix ships.

## Numerics
HF numerics check (`numerical_tests_gemma4.py`), `transformers` 5.27.1, torch 2.16 nightly, CPU, fp32,
base checkpoints:

| Size | Text KL | Image KL | Audio KL | Max logit diff |
| --- | --- | --- | --- | --- |
| E2B | 0 | 0 | 0 | 0 |
| E4B | 0 | 0 | 0 | 0 |
| 12B | 0 | 0 | 0 | 0 |
| 26B-A4B | 0 | 3.7e-9 | - | 5.0e-3 (image) |
| 31B | 0 | 0 | - | 0 |

Training convergence: not yet run (see Known issues).

## Testing
- CPU: `pytest tests/unit_tests/cpu/models/gemma4 tests/unit_tests/cpu/recipes/test_gemma4.py tests/unit_tests/cpu/models/test_build_model_config.py` -> 178 passed, 10 skipped (the skips need real weights or opt-in env vars).
- New tests and what each catches:
  - `test_gemma4_hf_config`: a hard-coded size drifting from the released `config.json`.
  - `test_gemma4_mm_training`: missing encoder FLOPs estimators / wrong remat container paths / untyped media inputs on the training path.
  - `test_gemma4_remat`: selective remat policies (save `*.linear`, `attention.*`, `*`) diverging from no remat (they raised before the markers were added).
  - `test_gemma4_torch_fixes`: the scalar fix missing a writer binding depending on import order (fails without the fix).
- 1 GPU (H100, tiny model with the real head dims 256/512, fp32, T=1024, two documents): flex vs SDPA
  loss rel 6e-8; flex run-to-run bitwise. Standalone kernel comparison flex vs SDPA: <= 1.4e-5 rel on
  out/dq/dk/dv at head_dim 256 and 512, with and without `max_autotune` + `coordinate_descent_tuning`
  (the upstream FlexInnerAttention settings).
- Not run: GPU unit tests (`tests/unit_tests/gpu/models/gemma4`), the integration tests `gemma4_fsdp`
  and `gemma4_moe_fsdp+tp+sp`, multi-GPU parity. The node's GPUs were occupied.

## Known issues / follow-ups
- No parallelism is verified on real ranks yet: TP/SP are declared and type-checked on one GPU with a fake
  process group. CP, PP and EP raise `ValueError`; the multimodal model also rejects TP.
- Convergence on C4, multi-node runs and MI355X/ROCm are not verified.
- Model-level fp32 gradients differ from SDPA by up to 8.7e-3 relative on the tiny model; the kernels alone
  agree to 1e-5. The gap is the same with global layers on SDPA, so it comes from the sliding layers. Not yet explained.
- Multimodal attention (`Gemma4MultimodalSDPAInnerAttention`) builds a dense `[T, T]` mask; there is no
  multimodal data pipeline yet.
- 31B fp32: the first backward in a process has produced NaN or very large gradients, in HF as well.
- `Gemma4LMHead` is the third model-local soft-capped head (with inkling2, muse_glimmer); a shared one in
  `models/common` would need a dtype option.

## Self-review
pr-review (branch mode) at 1172f6208. Fixed: the scalar fix missed torch_checkpointing's binding of the
writer; `gemma4_add_towers` never ran its size check from the CLI and warned instead of raising; README
commands that did not run; MoE norm validation by `assert`; TP+SP integration entry without typechecking.
Not addressed:
- Host syncs in the multimodal forward (`_scatter`'s `int(mask.sum())`, `mask.any()`, boolean indexing,
  vision `padding.any()`) -- checking media counts needs them; moving the checks to `preprocess_inputs`
  is a follow-up.
- `torch_fixes` patches torch on import -- a side effect, kept model-local on purpose until the torch fix ships.
- `transformers`/`safetensors` imported via `pytest.importorskip` in tests, and `requirements.txt`
  symlinks the shared VLM list unpinned -- following existing models.
