"""Check fresh decode outputs and handling of in-place lengths updates."""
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
    parser.add_argument("case", choices=("P4", "P5"))
    args = parser.parse_args()
    mod = probe.load(args.source, args.source.stem)
    sys.modules["indexer_fwd_v41"] = mod
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as bench

    batch = 1 if args.case == "P4" else 16
    q, keys, weights = bench.make_inputs(batch, 1, 2048, 1)
    q = bench.fp4_fake_quant(q)
    keys = bench.fp4_fake_quant(keys[:, :, 0, :])
    lengths = torch.full((batch, 1), 2048, dtype=torch.int32)
    live = lengths.npu()
    expected = reference(q, keys, weights)

    def call():
        if batch == 1:
            result = mod.indexer_fwd_v41_topk(q[0], keys[0], weights[0], live[0])
        else:
            result = mod.indexer_fwd_v41_topk_batched(q, keys, weights, live)
        return tuple(tensor.reshape(batch, 512) for tensor in result)

    initial = call()
    first_copy = tuple(tensor.cpu() for tensor in initial)
    probe.check_topk(expected, lengths.flatten(), initial, 512)
    lengths[:, 0] = 1500 - torch.arange(batch, dtype=torch.int32)
    live.copy_(lengths)
    updated = call()
    probe.check_topk(expected, lengths.flatten(), updated, 512)
    for original, snapshot, recent in zip(initial, first_copy, updated):
        assert original.data_ptr() != recent.data_ptr(), "returned outputs share storage"
        torch.testing.assert_close(original.cpu(), snapshot, atol=0, rtol=0)
    probe.emit(case=args.case, variant=args.source.stem, output_ownership="pass", live_lengths="pass")


if __name__ == "__main__":
    main()
