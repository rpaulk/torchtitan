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

FSDP only: TP, CP and PP raise. The recipes write a DCP checkpoint at the last
step, not an HF export, because the export refuses frozen parameters.
