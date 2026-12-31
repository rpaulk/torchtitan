# Nemotron-Labs-Diffusion 8B

A Ministral3-8B-shaped decoder that NVIDIA continued training from Ministral 3
8B (Mistral AI) with a next-token loss plus a masked block-diffusion loss. The
two share one set of weights; only the attention mask differs.

Settings come from the checkpoint's `config.json`.

## Training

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

## Checked against the checkpoint code

Tiny random models on CPU, and the released weights in bf16 and fp32: both
streams' logits and the loss.

Gradients (supplementary, not a requirement) were compared too.

## Parallelism

Verified: FSDP, SFT on 2 GPUs.

## Not ported

The diffusion and self-speculative samplers, the `linear_spec_lora` drafter, the
vision variant. The dual-stream mask does not support CP or PP (both raise), and
TP is untested.

## Tests

`tests/unit_tests/cpu/models/nemotron_labs`; set
`NEMOTRON_LABS_DIFFUSION_HF_PATH` / `NEMOTRON_LABS_SIGMA_HF_PATH` for the parity
tests. The backward tests are in `tests/unit_tests/gpu/models/nemotron_labs`.
