"""Validate both AIV rows and in-place lengths updates on prefill shapes."""
import argparse
from pathlib import Path
import sys

import torch

TODO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TODO / "p40"))
from validate import probe, reference

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("case", choices=("P2", "P3"))
    parser.add_argument("--extra-edges", type=int, nargs="*", default=[])
    args = parser.parse_args()
    mod = probe.load(args.source, args.source.stem)
    sys.modules["indexer_fwd_v41"] = mod
    sys.path.insert(0, str(TODO.parent / "bench"))
    import bench_spec as bench

    _, batch, rows, context, ratio, _ = next(row for row in bench.CASES if row[0] == args.case)
    n = context // ratio
    q, keys, weights = bench.make_inputs(batch, rows, n, ratio)
    q = bench.fp4_fake_quant(q)
    keys = bench.fp4_fake_quant(keys[:, :, 0, :])
    edges = torch.tensor([0, 1, 63, 64, 65, 511, 512, 513,
                          575, 576, 577, 1023, 1024, 1025, 2047, 2048,
                          *args.extra_edges], dtype=torch.int32)
    repeats = (batch * rows + edges.numel() - 1) // edges.numel()
    lengths = edges.repeat(repeats)[:batch * rows].reshape(batch, rows)
    live = lengths.npu()
    expected = reference(q, keys, weights)
    for step in ("initial", "in_place_update"):
        if step == "in_place_update":
            lengths = lengths.roll(1, dims=1)
            live.copy_(lengths)
        if batch == 1:
            idx, val = mod.indexer_fwd_v41_topk(q[0], keys[0], weights[0], live[0])
        else:
            idx, val = mod.indexer_fwd_v41_topk_batched(q, keys, weights, live)
        result = idx.reshape(-1, 512), val.reshape(-1, 512)
        probe.check_topk(expected, lengths.flatten(), result, 512)
        probe.emit(case=args.case, variant=args.source.stem, test=step, correctness="pass")


if __name__ == "__main__":
    main()
