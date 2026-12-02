"""Compare exact two-level top-k with the existing long decode selector."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "todo/p37"))
import probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("P6", "P7", "P8"), required=True)
    parser.add_argument("--shards", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--fixture", choices=("bench", "ties"), default="bench")
    parser.add_argument("--profile", choices=("flat", "sharded"), default=None)
    args = parser.parse_args()
    source = PROJECT / "runs/p52-develop/sources/p50_hist_register.py"
    mod = probe.load(source, "p50_hist_register")
    sys.modules["indexer_fwd_v41"] = mod
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as bench

    _, batch, rows, length, ratio, _ = next(row for row in bench.CASES if row[0] == args.case)
    n = length // ratio
    k = 512
    shard_n = n // args.shards
    if args.fixture == "bench":
        q, keys, weights = bench.make_inputs(batch, rows, n, ratio)
        q = bench.fp4_fake_quant(q)
        keys = bench.fp4_fake_quant(keys[:, :, 0, :])
        logits = mod.indexer_fwd_v41(q[0], keys[0], weights[0], n, apply_mask=False)
    else:
        scores = torch.rand((1, n), generator=torch.Generator().manual_seed(53)) + 0.25
        for part in range(args.shards):
            count = k + part + 1
            start = part * shard_n + 63
            scores[0, start:start + count] = 2.0
        logits = scores.npu()
    shard_logits = logits.reshape(args.shards, shard_n)
    offsets = (torch.arange(args.shards, dtype=torch.int32) * shard_n).npu().reshape(-1, 1)

    def flat():
        return mod.topk_tl(logits, k)

    def local():
        return mod.topk_tl(shard_logits, k)

    def merge(values):
        return mod.topk_tl(values.reshape(1, -1), k)

    def stitch(local_idx, pos):
        return torch.gather((local_idx + offsets).reshape(1, -1), 1, pos.long())

    def sharded():
        li, lv = local()
        pos, vals = merge(lv)
        return stitch(li, pos), vals

    if args.profile:
        call = flat if args.profile == "flat" else sharded
        call()
        torch.npu.synchronize()
        import torch_npu

        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU, torch_npu.profiler.ProfilerActivity.CPU],
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                f"trace-{args.case}-{args.profile}-{args.shards}"),
        ) as prof:
            call()
            torch.npu.synchronize()
            prof.step()
        return

    expected = logits.cpu()
    lengths = torch.tensor([n], dtype=torch.int32)
    for name, call in (("flat", flat), ("sharded", sharded)):
        probe.check_topk(expected, lengths, call(), k)
        probe.emit(case=args.case, variant=name, shards=args.shards,
                   fixture=args.fixture, correctness="pass")
    if args.fixture == "bench":
        li, lv = local()
        pos, _ = merge(lv)
        probe.measure(args.case, {"flat": flat, "sharded": sharded},
                      SimpleNamespace(warmup=3, samples=6, inner=10))
        probe.measure(args.case, {"local": local, "merge": lambda: merge(lv),
                                  "stitch": lambda: stitch(li, pos)},
                      SimpleNamespace(warmup=3, samples=6, inner=10))


if __name__ == "__main__":
    main()
