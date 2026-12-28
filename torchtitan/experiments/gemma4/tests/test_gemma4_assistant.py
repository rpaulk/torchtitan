"""MTP drafter (``-it-assistant``) parity with HF Gemma4AssistantForCausalLM on tiny random models."""

import pytest
import torch
from transformers import Gemma4TextConfig
from transformers.models.gemma4_assistant.modeling_gemma4_assistant import (
    Gemma4AssistantConfig,
    Gemma4AssistantForCausalLM,
)

from torchtitan.experiments.gemma4.assistant import (
    assistant_state_dict_from_hf,
    build_assistant_config,
)
from torchtitan.experiments.gemma4.model import GLOBAL, SLIDING

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VOCAB, BACKBONE, WINDOW = 256, 64, 8


def _text_config(**kw) -> dict:
    base = dict(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        sliding_window=WINDOW,
        layer_types=["sliding_attention"] * 3 + ["full_attention"],
        num_kv_shared_layers=4,
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=0,
        final_logit_softcapping=None,
    )
    base.update(kw)
    return base


def _hf_assistant(ordered: bool) -> Gemma4AssistantForCausalLM:
    torch.manual_seed(0)
    config = Gemma4AssistantConfig(
        text_config=_text_config(),
        backbone_hidden_size=BACKBONE,
        use_ordered_embeddings=ordered,
        num_centroids=16,
        centroid_intermediate_top_k=4,
    )
    model = Gemma4AssistantForCausalLM(config)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.1)
        if ordered:
            model.masked_embedding.token_ordering.copy_(torch.randperm(VOCAB))
    model.model.config._attn_implementation = "sdpa"
    return model.eval()


def _to_as_loaded(hf, dtype):
    """Cast like ``from_pretrained``: RoPE ``inv_freq`` stays fp32, as computed on CPU."""
    kept = {n: b.clone() for n, b in hf.named_buffers() if "inv_freq" in n}
    hf.to(DEVICE, dtype)
    for name, value in kept.items():
        module, _, leaf = name.rpartition(".")
        setattr(hf.get_submodule(module), leaf, value.to(DEVICE))
    return hf


def _ours(hf, dtype):
    # to_dict() drops global_head_dim, which released config.json files carry.
    text = dict(hf.config.text_config.to_dict(), global_head_dim=32)
    config = build_assistant_config(
        dict(hf.config.to_dict(), text_config=text), seq_len=64
    )
    with torch.device(DEVICE):
        model = config.build()
        model.init_states()
    state = assistant_state_dict_from_hf(hf.state_dict(), config)
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    # Tied: one parameter, listed once by named_parameters.
    assert model.lm_head.weight is model.tok_embeddings.weight
    state.pop("lm_head.weight")
    assert set(state) - set(buffers) == set(params)
    with torch.no_grad():
        for name, value in state.items():
            target = params[name] if name in params else buffers[name]
            if target.is_floating_point():
                value = value.to(dtype)
                target.data = value.to(DEVICE)
            else:
                target.copy_(value)
    return model.eval()


@pytest.mark.parametrize("kv_len", [5, 30])
@pytest.mark.parametrize("ordered", [False, True])
def test_drafter_matches_hf(ordered, kv_len):
    dtype = torch.bfloat16 if DEVICE == "cuda" else torch.float32
    hf = _to_as_loaded(_hf_assistant(ordered), dtype)
    ours = _ours(hf, dtype)
    gen = torch.Generator().manual_seed(1)
    rand = lambda *shape: torch.randn(*shape, generator=gen).to(DEVICE, dtype)
    inputs = rand(1, 1, 2 * BACKBONE)
    kv = {
        "sliding_attention": (rand(1, 1, kv_len, 16), rand(1, 1, kv_len, 16)),
        "full_attention": (rand(1, 1, kv_len, 32), rand(1, 1, kv_len, 32)),
    }
    positions = torch.tensor([[kv_len - 1]], device=DEVICE)
    with torch.no_grad():
        ref = hf(inputs_embeds=inputs, position_ids=positions, shared_kv_states=kv)
        # ours takes K/V as [T, H, head_dim]
        names = {"sliding_attention": SLIDING, "full_attention": GLOBAL}
        states = {
            names[t]: tuple(x[0].transpose(0, 1) for x in pair) for t, pair in kv.items()
        }
        logits, hidden = ours(inputs[0], positions[0], states)
    assert torch.equal(logits, ref.logits[0])
    assert torch.equal(hidden, ref.last_hidden_state[0])


def test_target_stores_kv_for_the_drafter_without_kv_sharing():
    """HF stores each layer type's last K/V even when no target layer reuses it."""
    from torchtitan.experiments.gemma4.flavors import kv_sharing_modes

    for n_shared in (0, 2):
        config = Gemma4TextConfig(**_text_config(num_kv_shared_layers=n_shared))
        config.layer_types = ["sliding_attention", "full_attention"] * 2
        assert (
            kv_sharing_modes(config.layer_types, n_shared) == config.kv_sharing_modes
        )
