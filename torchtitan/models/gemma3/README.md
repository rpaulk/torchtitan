# Gemma 3

Text model and SigLIP vision tower of Gemma 3, built on the modules of
`models/gemma4`.

## Not verified

No training run has been made and no recipe exists. On the real `27b` weights
(one GPU), fp32 matched HF, but the bf16 gradient error vs HF fp32 was 0.279 for
text with FlexAttention against HF bf16's 0.110 (2.5x; SDPA 0.110), and about 20
(HF bf16 22) for images. The other released sizes were not compared. The
comparison has not been rerun since the code moved here.

Unit tests (tiny random HF models):
`tests/unit_tests/cpu/models/gemma3/test_gemma3.py`.
