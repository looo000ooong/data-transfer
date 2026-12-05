"""Check accuracy and paired timings for the complete p89 entry point."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import indexer_fwd_v41 as candidate


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "todo/p40"))
from validate import probe, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[f"P{i}" for i in range(1, 9)])
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as bench

    _, batch, rows, context, ratio, _ = next(row for row in bench.CASES if row[0] == args.case)
    n = context // ratio
    top = min(512, n)
    q, keys, weights = bench.make_inputs(batch, rows, n, ratio)
    q = bench.fp4_fake_quant(q)
    keys = bench.fp4_fake_quant(keys[:, :, 0, :])
    lengths = bench.visible_lens(rows, n, ratio).repeat(batch, 1)
    live = lengths.npu()
    expected = reference(q, keys, weights)

    def call(module):
        if batch == 1:
            return module.indexer_fwd_v41_topk(q[0], keys[0], weights[0], live[0], topk=top)
        return module.indexer_fwd_v41_topk_batched(q, keys, weights, live, topk=top)

    calls = {"current": lambda: call(candidate.baseline), "p88_integrated": lambda: call(candidate)}
    for name, fn in calls.items():
        actual = tuple(x.reshape(batch * rows, top) for x in fn())
        probe.check_topk(expected, lengths.flatten(), actual, top)
        probe.emit(case=args.case, variant=name, correctness="pass")
    calls["cann"] = bench.baseline_call(q, keys.unsqueeze(2), weights, batch, rows, n, top, ratio, rows > 1)
    if args.reverse:
        calls = dict(reversed(list(calls.items())))
    probe.measure(args.case, calls, SimpleNamespace(warmup=8, samples=16, inner=20))


if __name__ == "__main__":
    main()
