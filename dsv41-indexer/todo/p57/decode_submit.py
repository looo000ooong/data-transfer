"""Separate decode wrapper setup from buffer allocation using the same kernels."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "todo/p40"))
from validate import probe, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("case", choices=("P4", "P5"))
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--compare-cann", action="store_true")
    args = parser.parse_args()
    mod = probe.load(args.source, args.source.stem)
    sys.modules["indexer_fwd_v41"] = mod
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as bench

    _, batch, rows, length, ratio, _ = next(row for row in bench.CASES if row[0] == args.case)
    m, n, k = batch * rows, length // ratio, 512
    q, keys, weights = bench.make_inputs(batch, rows, n, ratio)
    q = bench.fp4_fake_quant(q)
    keys = bench.fp4_fake_quant(keys[:, :, 0, :])
    lengths = torch.full((batch, rows), n, dtype=torch.int32)
    vis = lengths.npu()
    flat_vis = vis.reshape(-1)
    q_arg = q.reshape(m, mod.H, mod.D).contiguous()
    keys_arg = keys.reshape(batch * n, mod.D).contiguous()
    weights_arg = weights.reshape(m, mod.H).contiguous()
    score = mod._score_kernel_small(mod.H, mod.D, mod.BLK_N_SMALL, mod.NUM_BLOCKS, 1, rows, batch)
    select = mod._topk_kernel(m, n, k, 56, mod.CAP, mod.NL, k, 0)

    def allocate():
        logits = torch.empty((m, n), device=q.device, dtype=torch.float32)
        idx = torch.empty((m, k), device=q.device, dtype=torch.int32)
        return logits, logits.view(-1), idx, torch.empty_like(idx, dtype=torch.float32)

    def submit(logits, flat_logits, idx, val):
        score(q_arg, keys_arg, weights_arg, flat_logits)
        select(logits, idx, val, flat_vis)
        return idx, val

    def wrapped():
        if args.case == "P4":
            return mod.indexer_fwd_v41_topk(q[0], keys[0], weights[0], vis[0], topk=k)
        return mod.indexer_fwd_v41_topk_batched(q, keys, weights, vis, topk=k)

    def bound():
        return submit(*allocate())

    workspace = allocate()

    def reused():
        return submit(*workspace)

    calls = {"wrapped": wrapped, "bound": bound, "reused": reused}
    expected = reference(q, keys, weights)
    for name, call in calls.items():
        actual = tuple(t.reshape(m, k) for t in call())
        probe.check_topk(expected, lengths.flatten(), actual, k)
        probe.emit(case=args.case, variant=name, correctness="pass")
    if args.compare_cann:
        cann_keys = keys.unsqueeze(2)
        meta = bench.c.lightning_indexer_metadata(
            bench.H, 1, bench.D, k, batch_size=batch,
            max_seqlen_q=rows, max_seqlen_k=n, layout_q="BSND", layout_k="BSND",
            mask_mode=0, cmp_ratio=1,
        )

        def cann():
            return bench.c.lightning_indexer(
                q, cann_keys, weights, k, metadata=meta, max_seqlen_q=rows,
                layout_q="BSND", layout_k="BSND", mask_mode=0, cmp_ratio=1, return_value=1,
            )

        calls["cann"] = cann
    probe.measure(args.case, calls, SimpleNamespace(warmup=5, samples=12, inner=20))

    if args.trace_dir is not None:
        import torch_npu

        for name, call in calls.items():
            with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.NPU, torch_npu.profiler.ProfilerActivity.CPU],
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(args.trace_dir / name)),
            ) as profiler:
                call()
                torch.npu.synchronize()
                profiler.step()


if __name__ == "__main__":
    main()
