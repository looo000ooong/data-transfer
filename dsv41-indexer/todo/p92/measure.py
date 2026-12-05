"""Check accuracy and paired timings for the complete p92 entry point."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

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

    calls = {
        "current": lambda: call(candidate.baseline),
        "p91": lambda: call(candidate.old_fusion),
        "p92_integrated": lambda: call(candidate),
    }
    if args.case not in ("P6", "P7", "P8"):
        del calls["p91"]
    for name, fn in calls.items():
        actual = tuple(x.reshape(batch * rows, top) for x in fn())
        probe.check_topk(expected, lengths.flatten(), actual, top)
        probe.emit(case=args.case, variant=name, correctness="pass")
    if args.case == "P7" and not args.reverse:
        first = calls["p92_integrated"]()
        saved = tuple(t.cpu() for t in first)
        for visible in (0, 1, 511, 512, 513, 4095, 4096, 4097, 28673, 32767, 32768):
            live.fill_(visible)
            actual = calls["p92_integrated"]()
            probe.check_topk(expected, lengths.new_tensor([visible]), actual, 512)
            assert all(old.data_ptr() != new.data_ptr() for old, new in zip(first, actual))
        for old, copy in zip(first, saved):
            assert old.cpu().equal(copy)
        zero = torch.zeros_like(weights[0])
        ii, vv = candidate.indexer_fwd_v41_topk(q[0], keys[0], zero, live[0])
        torch.testing.assert_close(ii.cpu()[0], torch.arange(512, dtype=torch.int32))
        torch.testing.assert_close(vv.cpu(), torch.zeros((1, 512)), rtol=0, atol=0)
        signed = -weights.abs()
        probe.check_topk(reference(q, keys, signed), lengths.flatten(),
                         candidate.indexer_fwd_v41_topk(q[0], keys[0], signed[0], live[0]), 512)
        probe.emit(case="P7", live_lengths="pass", output_ownership="pass", ties="pass", signed="pass")
    calls["cann"] = bench.baseline_call(q, keys.unsqueeze(2), weights, batch, rows, n, top, ratio, rows > 1)
    if args.reverse:
        calls = dict(reversed(list(calls.items())))
    probe.measure(args.case, calls, SimpleNamespace(warmup=8, samples=16, inner=20))


if __name__ == "__main__":
    main()
