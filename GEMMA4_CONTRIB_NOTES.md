# Gemma 4 upstream contribution -- working notes (WIP: REMOVE BEFORE THE UPSTREAM PR)

Committed on `gemma4-contrib` for sharing; delete this file and PR_DESCRIPTION_gemma4.md before the
real PR. Draft PR #4481 (update, don't replace) tracks `feat/gemma4-support`; nothing goes upstream
without the owner's approval.
Hardware: this node has 8x H100 80GB (NVLink, NV18 all-to-all), ~1.8 TB RAM. Single node only, nothing
multi-node. Torch: `.venv` (torch 2.16 nightly cu130). GPUs were held by root vLLM processes (~8 GB free each). Upstream CI/goldens also run on 8 GPUs on one node,
so all required evidence can be produced here; only multi-node runs stay unverified (CONTRIBUTING.md asks
for them only "if necessary" and offers help from the torchtitan team). 31B full training may not fit
(~500 GB weights+AdamW vs 640 GB HBM, estimate): use a small size for convergence.
Second setup (partners): 32x MI355X, multi-node -> large-size convergence (26b_a4b, 31b) and multi-node
FSDP / FSDPxTP verification. get_peak_flops knows MI355X and H100, so MFU is reported on both.
Re-check flex global layers on MI355X: the old flex-autotune wrong-grad finding was on ROCm.

## Throughput / MFU
- Not required for a new model: the PR template's Performance section is "only if relevant ... before vs.
  after", and a new model has no before. CONTRIBUTING.md: TPS/MFU "should meet expectations"; multi-node
  "if necessary".
- Optional publication path: `docs/benchmarks/[model]_[hardware]_[date]_[entity].md` (entity, hardware +
  interconnect, resolved config via --print-config, versions, repro notes). Separate from the model PR.
- MFU is only as right as our FLOPs estimator (multimodal estimator missing unless step 1 = (a)).
- Perf runs: >= 10 steps (`.claude/CLAUDE.md`).
Plan: break the work up model by model to contribute back.

## What upstream requires as accuracy evidence for a new model
Sources: `torchtitan/models/README.md` (Testing and Benchmarking), `.claude/rules/models.md`,
CONTRIBUTING.md (Proof of Value / Loss), `.claude/CLAUDE.md` (Validating Numerics, item 6),
`scripts/checkpoint_conversion/README.md`, `tests/README.md`.

1. **HF numerics check** (required): load the same checkpoint into torchtitan and HF, same input,
   compare outputs. Convention: `scripts/checkpoint_conversion/numerical_tests_<model>.py`
   (logits / KL divergence; see `numerical_tests_qwen3_5.py`). Greedy decode = quick sanity check.
2. **Model README** (required): the HF numerics check, plus parallelisms supported AND verified.
3. **Loss convergence** (required for computation changes; a new model is one): end-to-end on a
   representative dataset (e.g. C4); compare with a verified baseline if one exists.
4. **CI tests** (required): unit + integration tests under `tests/`, workflows if needed.
   Golden numerics files are opt-in ("selected" integration tests), not required.

## What the rules do NOT require
- Gradients matching HF: not required anywhere.
- Logits: not named as "numerics"; they're implied only by the HF numerics check (my reading).
- "Numerics" = loss and grad_norm (`.claude/CLAUDE.md` item 6).
- Bitwise identity applies only to NON-computation changes (refactors, AC), before vs. after
  against a base commit, never against HF:
  - CONTRIBUTING.md / CLAUDE.md: identical **loss** (seed, deterministic).
  - Review checklist + PR-description template: bitwise loss **and grad_norm**, per layout touched.
  - "Two runs bit-wise identical" in CLAUDE.md is a determinism statement, not a requirement.

## Decisions taken
- Shared torchtitan code stays untouched; torch scalar workaround lives in `models/gemma4/torch_fixes.py`
  (reviewer push-back accepted).
- Inference-only drafter (`assistant.py`) dropped from this PR; stays on `gemma4-native`.
- Multimodal (vision/audio) stays in this PR. Gemma-specific vision encoder kept (shared blocks don't fit).
- **Hard-code released flavors** in `flavors.py`; drop `hf_assets_path` / `config.json` reads;
  `MODEL_FLAVORS` dict; `build_model_config(flavor, *, parallelism=...)`. (Convention + tooling
  compatibility, not a written rule.)
- **Global layers move to flex.** SDPA kept only as a CPU parity-test backend. Not a rule violation
  question: upstream rejected SDPA (PR #3571) because its wrapper couldn't do document masking;
  ours does. Caveat: upstream `FlexInnerAttention` forces `max_autotune` + `coordinate_descent_tuning`
  (ClassVar), which earlier ROCm testing blamed for wrong head_dim-512 grads. On H100 / torch 2.16 it
  does NOT reproduce: kernel flex vs SDPA <= 1.4e-5 rel with and without autotune, flex run-to-run
  bitwise. Still check on MI355X/ROCm.
- Docstrings: short, upstream style, ASCII, no process narrative.

- **Multimodal trains in this PR** (user, decided): add flops estimators + fix vision remat path;
  HF check, CI and convergence cover text + image + audio.
- Released config.json (base and -it) verified identical to the test copies under
  `tests/unit_tests/cpu/models/gemma4/configs/` for all five sizes; hard-coded flavors come from these.

## Status (gemma4-contrib)
- HF numerics (`numerical_tests_gemma4.py`, CPU fp32, base checkpoints): KL 0 on all five sizes except
  26B-A4B image (KL 3.7e-9, max dlogit 5e-3).
- Multimodal trains (FLOPs estimators, remat path, preprocess_inputs); no MM data pipeline yet.
- Selective remat policies fixed (bitwise vs no remat); torch_fixes covers torch_checkpointing's binding.
- CPU suite: 178 passed, 10 skipped.
- Not run (GPUs busy): GPU unit tests, integration tests gemma4_fsdp / gemma4_moe_fsdp+tp+sp,
  convergence, real multi-rank parallelism, perf.

## Open
- Model-level fp32 grad gap flex vs SDPA up to 8.7e-3 on the tiny model, not from the attention kernel
  (same with global layers on SDPA; kernels agree to 1e-5). Look at masks/metadata/positions.
- Host syncs in the multimodal forward (_scatter count checks etc.): move checks to preprocess_inputs.
- Push needs the key in `.env` (renamed copy of the rpaulk account key); author is rmangler@gmail.com.
