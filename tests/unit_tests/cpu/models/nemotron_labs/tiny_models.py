# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tiny random reference and native Nemotron-Labs models.

The reference classes are the modeling code that ships with the checkpoints:
set ``NEMOTRON_LABS_DIFFUSION_HF_PATH`` and ``NEMOTRON_LABS_SIGMA_HF_PATH`` to
the downloaded model directories.
"""

import json
import os
import sys
from functools import partial

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.nemotron_labs_diffusion import make_model_config
from torchtitan.models.nemotron_labs_diffusion.model import dual_stream_mask
from torchtitan.models.nemotron_labs_sigma import make_model_config as make_sigma_config

SEQ, VOCAB, BLOCK, DIM = 24, 128, 4, 64
DIFFUSION_PATH = os.environ.get("NEMOTRON_LABS_DIFFUSION_HF_PATH")
SIGMA_PATH = os.environ.get("NEMOTRON_LABS_SIGMA_HF_PATH")


def hf_config(**overrides):
    """A tiny version of the released config.json."""
    rope = {
        "rope_type": "yarn",
        "rope_theta": 1000000.0,
        "factor": 16.0,
        "original_max_position_embeddings": 16384,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "llama_4_scaling_beta": 0.1,
    }
    config = dict(
        vocab_size=VOCAB,
        hidden_size=DIM,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hidden_act="silu",
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        rope_parameters=rope,
        initializer_range=0.02,
        attention_bias=False,
        mlp_bias=False,
        sliding_window=None,
        tie_word_embeddings=False,
        mask_token_id=1,
        block_size=BLOCK,
        dlm_paradigm="block_diff",
    )
    config.update(overrides)
    return config


def _sigma_hf_config(**overrides):
    config = hf_config(
        embed_dim=16,
        replaid_selfcond=True,
        replaid_clean_ar_embedding=True,
        replaid_disable_output_prior=False,
        replaid_disable_time_conditioning=False,
        schedule_parameterization="projected_bernstein",
        schedule_degree=8,
    )
    config.update(overrides)
    return config


def _reference_class(path, module, name):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    return get_class_from_dynamic_module(f"{module}.{name}", path)


def _randomize(model):
    # Ones-initialized norms would hide a permutation mistake.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
            elif p.dim() == 2:
                p.normal_(std=0.1)


def _load(cfg, reference):
    model = cfg.build()
    model.init_states()
    adapter = model.state_dict_adapter_cls(cfg, None)
    converted = adapter.from_hf(dict(reference.state_dict()))
    missing, unexpected = model.load_state_dict(converted, strict=False)
    names = dict(model.named_parameters())
    assert not unexpected, unexpected
    assert not [n for n in missing if n in names], missing
    return model, adapter


def diffusion_pair(paradigm, objective, **hf_overrides):
    torch.manual_seed(0)
    hf = hf_config(dlm_paradigm=paradigm, **hf_overrides)
    module = "modeling_nemotron_labs_diffusion"
    cls = _reference_class(DIFFUSION_PATH, module, "NemotronLabsDiffusionModel")
    config_cls = _reference_class(
        DIFFUSION_PATH,
        "configuration_nemotron_labs_diffusion",
        "NemotronLabsDiffusionConfig",
    )
    reference = cls(config_cls(**json.loads(json.dumps(hf))))
    # The reference compiles its flex kernel with autotuning and builds its
    # mask on CUDA; run both on CPU.
    module_globals = sys.modules[cls.__module__]
    module_globals.fused_flex_attention = flex_attention
    module_globals.create_block_mask = partial(create_block_mask, device="cpu")
    _randomize(reference)
    cfg = make_model_config(
        "flex",
        objective=objective,
        seq_len=SEQ,
        parallelism=ParallelismConfig(),
        hf=hf,
    )
    model, adapter = _load(cfg, reference)
    return reference, model, adapter


def sigma_pair():
    """The reference and our model, with tokens, positions and the mask."""
    torch.manual_seed(0)
    hf = _sigma_hf_config()
    cls = _reference_class(
        SIGMA_PATH, "modeling_nemotron_labs_sigma", "NemotronLabsSigmaModel"
    )
    config_cls = _reference_class(
        SIGMA_PATH,
        "configuration_nemotron_labs_sigma",
        "NemotronLabsSigmaConfig",
    )
    reference = cls(config_cls(**json.loads(json.dumps(hf)))).eval()
    _randomize(reference)
    with torch.no_grad():
        reference.noise_schedule.increment_values.copy_(
            torch.softmax(torch.randn(8), 0)
        )
        reference.gamma_bounds.endpoint_values.copy_(torch.tensor([-3.0, 6.0]))
    cfg = make_sigma_config(seq_len=SEQ, parallelism=ParallelismConfig(), hf=hf)
    model, adapter = _load(cfg, reference)
    tokens = torch.randint(2, VOCAB, (SEQ + 1,))
    # Row i of the noisy half holds token i + 1 at position i + 1.
    positions = torch.cat([torch.arange(SEQ) + 1, torch.arange(SEQ)])
    metadata = {
        type(model.layers["0"].attention.inner_attention): dual_stream_mask(
            positions, positions // BLOCK, block_size=128
        )
    }
    return reference, model, adapter, tokens, positions, metadata
