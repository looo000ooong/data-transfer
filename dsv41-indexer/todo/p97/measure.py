"""Measure the shipped public entry and CANN on identical inputs."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "delivery"))
import indexer_topk as delivery

sys.path.insert(0, str(PROJECT / "todo/p40"))
from validate import probe, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[f"P{i}" for i in range(1, 9)])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reverse", action="store_true")
    mode.add_argument("--cann-only", action="store_true")
    args = parser.parse_args()

    # bench_spec has a legacy operator import. Always bind it to this checkout.
    sys.modules["indexer_fwd_v41"] = delivery
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as bench

    probe.emit(case=args.case, cann_module=bench.c.__file__)
    _, batch, rows, context, ratio, _ = next(row for row in bench.CASES if row[0] == args.case)
    n = context // ratio
    top = min(512, n)
    q, keys, weights = bench.make_inputs(batch, rows, n, ratio)
    q = bench.fp4_fake_quant(q)
    keys = bench.fp4_fake_quant(keys[:, :, 0, :])
    cann = bench.baseline_call(q, keys.unsqueeze(2), weights, batch, rows, n, top, ratio, rows > 1)
    calls = {"cann": cann}
    if not args.cann_only:
        lengths = bench.visible_lens(rows, n, ratio).repeat(batch, 1)
        live = lengths.npu()
        if batch == 1:
            def delivered():
                return delivery.indexer_fwd_v41_topk(q[0], keys[0], weights[0], live[0], topk=top)
        else:
            def delivered():
                return delivery.indexer_fwd_v41_topk_batched(q, keys, weights, live, topk=top)

        if not args.reverse:
            expected = reference(q, keys, weights)
            indices, values = delivered()
            assert indices.dtype == torch.int32 and values.dtype == torch.float32
            probe.check_topk(expected, lengths.flatten(),
                             (indices.reshape(batch * rows, top), values.reshape(batch * rows, top)), top)
            probe.emit(case=args.case, variant="delivery", correctness="pass")
        calls = {"delivery": delivered, "cann": cann} if args.reverse else {"cann": cann, "delivery": delivered}
    probe.measure(args.case, calls, SimpleNamespace(warmup=8, samples=16, inner=20))


if __name__ == "__main__":
    main()
