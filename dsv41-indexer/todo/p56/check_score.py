"""Compare every P4 score column with the independent CPU reference."""
import argparse
from pathlib import Path
import sys

import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "todo/p40"))
from validate import probe, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    mod = probe.load(args.source, args.source.stem)
    sys.modules["indexer_fwd_v41"] = mod
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as bench

    q, keys, weights = bench.make_inputs(1, 1, 2048, 1)
    q = bench.fp4_fake_quant(q)
    keys = bench.fp4_fake_quant(keys[:, :, 0, :])
    expected = reference(q, keys, weights)
    actual = mod.indexer_fwd_v41(q[0], keys[0], weights[0], 2048, apply_mask=False).cpu()
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    probe.emit(case="P4", variant=args.source.stem, dense_correctness="pass",
               columns=actual.shape[-1], max_abs_error=(actual - expected).abs().max().item())


if __name__ == "__main__":
    main()
