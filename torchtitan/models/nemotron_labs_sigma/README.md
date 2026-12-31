# Nemotron-Labs-Sigma 8B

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

## Parallelism

FSDP only: TP, CP and PP raise. Verified: CPT and SFT on 2 GPUs.

## HF numerics check

Released weights against the checkpoint's modeling code on ROCm: logits of the
same checkpoint and input, as relative L2 error. PASS. In float32 the errors are
4.5e-7 (logits) and 1.2e-6 (loss). In bfloat16, our logits are at 8.3e-4 against
the reference in float32; the reference in bfloat16 is at 6.0e-3. The script
that ran this is not in the repository;
`tests/unit_tests/cpu/models/nemotron_labs` has the tiny-model version.

Gradients (supplementary, not a requirement): float32 4e-5; bfloat16
0.087 (reference in bfloat16: 0.115).

## Checkpoints

The recipes write a DCP checkpoint at the last
step, not an HF export, because the export refuses frozen parameters.
