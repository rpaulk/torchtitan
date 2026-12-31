# Nemotron-Labs

Flavors `diffusion-8B` and `sigma-8B`. Sigma (`sigma.py`; its collator is `torchtitan_recipes/models/nemotron_labs_sigma_data.py`)
subclasses the diffusion model.

## Diffusion 8B

A Ministral3-8B-shaped decoder that NVIDIA continued training from Ministral 3
8B (Mistral AI) with a next-token loss plus a masked block-diffusion loss. The
two share one set of weights; only the attention mask differs.

Settings come from the checkpoint's `config.json`.

### Training

The batch is `[noisy stream || clean stream]` with one FlexAttention mask
(`dual_stream_mask`): noisy tokens see their own block in both directions and
earlier clean blocks, clean tokens are causal. `DiffusionCollator` builds it and
`TwoStreamCrossEntropyLoss` weights the masked tokens by `alpha / p`.

Recipes (`torchtitan_recipes.models.nemotron_labs`): `nemotron_labs_diffusion_8b_cpt`,
`nemotron_labs_diffusion_8b_sft`. They use `alpha = 0.3` from the technical
report; the released `config.json` leaves `dlm_loss_weight` unset.

Differences from the reference code:

- the noisy stream is shifted one token ahead, so it covers each document's end
  token and skips position 0;
- queries past position 16384 are scaled by the token's position in its
  document; the reference uses the index in the concatenated two-stream batch.

### Checked against the checkpoint code

Tiny random models on CPU, and the released weights in bf16 and fp32: both
streams' logits and the loss.

Gradients (supplementary, not a requirement) were compared too.

### Parallelism

Verified: FSDP, SFT on 2 GPUs.

### Not ported

The diffusion and self-speculative samplers, the `linear_spec_lora` drafter, the
vision variant. The dual-stream mask does not support CP or PP (both raise), and
TP is untested.

## Sigma 8B

Continuous (Gaussian) block diffusion over 16-dimensional token embeddings on the
Nemotron-Labs-Diffusion backbone ([arXiv:2610.02665](https://arxiv.org/abs/2610.02665)).
The report says it was warm-started from a 1T-token next-token checkpoint of the
same Ministral architecture, then trained for about 0.3T tokens.

The released code only samples, so the training loss follows the report: eqs.
(2)-(5) and the SFT setup of App. G.1. Recipes
(`torchtitan_recipes.models.nemotron_labs`): `nemotron_labs_sigma_8b_cpt`,
`nemotron_labs_sigma_8b_sft`.

Not implemented:

- the next-token term: the released base checkpoint has no next-token head;
- pretraining of the embedding matrix and noise schedule (SUSReg, repulsion,
  Riemannian Adam, projected schedule updates): these weights stay frozen, as in
  the report's SFT;
- the report's repair of the near-zero embedding rows of the chat-boundary ids
  before SFT, and its EOS padding of the last answer block;
- the samplers, self-speculation and the distilled variants.

### Parallelism

FSDP only: TP, CP and PP raise. Verified: CPT and SFT on 2 GPUs.

### HF numerics check

Released weights against the checkpoint's modeling code on ROCm: logits of the
same checkpoint and input, as relative L2 error. PASS. In float32 the errors are
4.5e-7 (logits) and 1.2e-6 (loss). In bfloat16, our logits are at 8.3e-4 against
the reference in float32; the reference in bfloat16 is at 6.0e-3. The script
that ran this is not in the repository;
`tests/unit_tests/cpu/models/nemotron_labs` has the tiny-model version.

Gradients (supplementary, not a requirement): float32 4e-5; bfloat16
0.087 (reference in bfloat16: 0.115).

### Checkpoints

The recipes write a DCP checkpoint at the last
step, not an HF export, because the export refuses frozen parameters.

## Tests

`tests/unit_tests/cpu/models/nemotron_labs`; set
`NEMOTRON_LABS_DIFFUSION_HF_PATH` / `NEMOTRON_LABS_SIGMA_HF_PATH` for the parity
tests. The backward tests are in `tests/unit_tests/gpu/models/nemotron_labs`.
