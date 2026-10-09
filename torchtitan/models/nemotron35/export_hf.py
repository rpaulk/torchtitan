"""Export a Nemotron 3.5 model-only DCP checkpoint as a standalone HF checkpoint.

The result loads directly in transformers / vLLM and matches the released
checkpoint tensor for tensor:

* trunk weights come from the trained DCP checkpoint;
* the multi-token-prediction head (``mtp.*``), which torchtitan does not build,
  is copied unchanged from the release;
* every tensor is stored in the release's dtype (bf16, fp32 where NVIDIA kept
  fp32, e.g. ``gate.e_score_correction_bias``);
* config, generation config, tokenizer and chat template are copied in.

Usage:
    python -m torchtitan.models.nemotron35.export_hf \\
        <dcp_dir> <out_dir> --hf_assets_path <release_dir> [--flavor lightning]
"""

import argparse
import os

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import HuggingFaceStorageWriter

from torchtitan.components.checkpointer import ModelWrapper
from torchtitan.models.nemotron35 import build_model_config
from torchtitan.models.nemotron35.state_dict_adapter import NemotronStateDictAdapter


@torch.inference_mode()
def export_hf(dcp_dir: str, out_dir: str, hf_assets_path: str, flavor: str) -> None:
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise FileExistsError(f"refusing to write into non-empty {out_dir}")
    config = build_model_config(flavor)
    with torch.device("cpu"):
        model = config.build()
    wrapper = ModelWrapper(model)
    state_dict = wrapper._get_state_dict()
    dcp.load(state_dict, checkpoint_id=dcp_dir)

    adapter = NemotronStateDictAdapter(config, hf_assets_path)
    hf_state_dict = adapter.hf_export_state_dict(adapter.to_hf(state_dict))
    del state_dict, wrapper, model

    dcp.save(
        hf_state_dict,
        storage_writer=HuggingFaceStorageWriter(
            path=out_dir,
            save_distributed=True,
            fqn_to_index_mapping=adapter.fqn_to_index_mapping,
            enable_consolidation=True,
            thread_count_consolidation=5,
        ),
    )
    adapter.hf_export_finalize(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dcp_dir", help="model-only DCP checkpoint (e.g. .../step-1000)")
    parser.add_argument("out_dir", help="new, empty output directory")
    parser.add_argument("--hf_assets_path", required=True, help="released HF checkpoint dir")
    parser.add_argument("--flavor", default="lightning")
    args = parser.parse_args()
    export_hf(args.dcp_dir, args.out_dir, args.hf_assets_path, args.flavor)


if __name__ == "__main__":
    main()
