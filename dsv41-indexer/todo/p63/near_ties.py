"""Exercise threshold-sensitive refinement against a reference on each build."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p37"))
import probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    mod = probe.load(args.source, args.source.stem)
    rng = torch.Generator().manual_seed(63)
    for n in (2048, 32768):
        scores = torch.full((4, n), 0.25)
        lengths = torch.tensor([n, n - 1, n - 63, n - 64], dtype=torch.int32)
        for row, visible in enumerate(lengths.tolist()):
            choices = torch.randperm(visible, generator=rng)[:641]
            steps = torch.arange(choices.numel()) // 2
            scores[row, choices] = 1.0 + steps * (0.000002 if row % 2 else 0.0002)
        result = mod.topk_tl(scores.npu(), 512, lengths.npu(), scan=True)
        probe.check_topk(scores, lengths, result, 512)
        probe.emit(variant=args.source.stem, context=n, near_ties="pass")


if __name__ == "__main__":
    main()
