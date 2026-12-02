"""Check compacted-vector boundaries and ties on the standalone selector."""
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
    generator = torch.Generator().manual_seed(52)
    for n, rows, scan in ((2048, 112, True), (32768, 8, False)):
        logits = torch.full((rows, n), 0.25)
        lengths = torch.full((rows,), n, dtype=torch.int32)
        counts = (512, 513, 543, 575, 576, 577, 639)
        for row in range(rows):
            take = counts[row % len(counts)]
            picks = torch.randperm(n, generator=generator)[:take]
            logits[row, picks] = 4.0
        idx, val = mod.topk_tl(logits.npu(), 512, lengths.npu(), scan=scan)
        probe.check_topk(logits, lengths, (idx, val), 512)
        probe.emit(variant=args.source.stem, context=n, rows=rows, correctness="pass")


if __name__ == "__main__":
    main()
