"""Write ZAYA's three diffusion tensors in Radman's sidecar layout."""
import argparse
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Zyphra draft-heads.safetensors")
    parser.add_argument("output", type=Path, help="mapped .safetensors for rad-sidecar --add")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    torch.set_num_threads(4)
    with safe_open(args.source, framework="pt", device="cpu") as source:
        weights = {
            "draft.output.weight": source.get_tensor("diffusion_output_layer.weight"),
            "draft.markov.pred": source.get_tensor("diffusion_markov_head.w1"),
            "draft.markov.succ": source.get_tensor("diffusion_markov_head.w2").T.contiguous(),
        }
        expected = {
            "draft.output.weight": (262272, 2048),
            "draft.markov.pred": (262272, 256),
            "draft.markov.succ": (262272, 256),
        }
        for name, weight in weights.items():
            if tuple(weight.shape) != expected[name] or weight.dtype != torch.bfloat16:
                raise ValueError(f"{name} has unexpected shape or dtype")
        save_file(weights, args.output)


if __name__ == "__main__":
    main()
