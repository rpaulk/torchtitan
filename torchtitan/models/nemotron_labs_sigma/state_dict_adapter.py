# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF Nemotron-Labs-Sigma names <-> TorchTitan names."""

from torchtitan.models.nemotron_labs_diffusion.state_dict_adapter import (
    NemotronLabsDiffusionStateDictAdapter,
)

_DIFFUSION_NAMES = {
    "replaid_embedding_matrix.matrix": "diffusion.embedding",
    "replaid_input_linear.weight": "diffusion.input_proj",
    "replaid_selfcond_linear.weight": "diffusion.selfcond_proj",
    "replaid_gamma_linear.weight": "diffusion.gamma_proj",
    "noise_schedule.increment_values": "diffusion.increments",
    "gamma_bounds.endpoint_values": "diffusion.endpoints",
}


class NemotronLabsSigmaStateDictAdapter(NemotronLabsDiffusionStateDictAdapter):
    def __init__(self, model_config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self.from_hf_map.update(_DIFFUSION_NAMES)
