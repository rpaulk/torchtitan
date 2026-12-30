# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The EXAONE and HyperCLOVA X recipes build against the released config.json."""

import unittest
from pathlib import Path

from torchtitan_recipes.models import exaone4, hyperclovax

_CONFIGS = Path(__file__).parents[1] / "models"

_CASES = (
    (exaone4, "exaone4_1p2b", "exaone4/configs/EXAONE-4.0-1.2B", 30),
    (exaone4, "exaone4_5_33b", "exaone4/configs/EXAONE-4.5-33B", 64),
    (
        hyperclovax,
        "hyperclovax_14b",
        "hyperclovax/configs/HyperCLOVAX-SEED-Think-14B",
        38,
    ),
    (
        hyperclovax,
        "hyperclovax_32b",
        "hyperclovax/configs/HyperCLOVAX-SEED-Think-32B",
        72,
    ),
)


class TestRecipes(unittest.TestCase):
    def test_every_recipe_builds(self):
        for module, name, assets, layers in _CASES:
            path = str(_CONFIGS / assets)
            for kind in ("pretrain", "cpt", "sft", "lora"):
                with self.subTest(f"{name}_{kind}"):
                    # The chat template path is only read by the data loader.
                    config = getattr(module, f"{name}_{kind}")(path)
                    self.assertEqual(len(config.model.layers), layers)
                    self.assertEqual(
                        config.checkpointer.initial_load_in_hf, kind != "pretrain"
                    )
                    self.assertEqual(config.hf_assets_path, path)


if __name__ == "__main__":
    unittest.main()
