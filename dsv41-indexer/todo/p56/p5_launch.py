"""Compare the P5 public call and preallocated two-launch diagnostic."""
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
    parser.add_argument("--trace-dir", type=Path)
    args = parser.parse_args()
    mod = probe.load(args.source, args.source.stem)
    sys.modules["indexer_fwd_v41"] = mod
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as bench

    b, s, n, k = 16, 1, 2048, 512
    q, keys, weights = bench.make_inputs(b, s, n, 2)
    q = bench.fp4_fake_quant(q)
    keys = bench.fp4_fake_quant(keys[:, :, 0, :])
    lengths = torch.full((b, s), n, dtype=torch.int32)
    vis = lengths.npu()
    q_arg = q.reshape(b * s, mod.H, mod.D).contiguous()
    keys_arg = keys.reshape(b * n, mod.D).contiguous()
    weights_arg = weights.reshape(b * s, mod.H).contiguous()
    flat_vis = vis.reshape(-1)
    logits = torch.empty((b * s, n), device=q.device, dtype=torch.float32)
    flat_logits = logits.reshape(-1)
    idx = torch.empty((b * s, k), device=q.device, dtype=torch.int32)
    val = torch.empty_like(idx, dtype=torch.float32)
    score = mod._score_kernel_small(mod.H, mod.D, mod.BLK_N_SMALL, mod.NUM_BLOCKS, 1, s, b)
    select = mod._topk_kernel(b * s, n, k, 56, mod.CAP, mod.NL, k, 0)

    def wrapped():
        return mod.indexer_fwd_v41_topk_batched(q, keys, weights, vis, topk=k)

    def prepared():
        score(q_arg, keys_arg, weights_arg, flat_logits)
        select(logits, idx, val, flat_vis)
        return idx, val

    calls = {"wrapped": wrapped, "prepared": prepared}
    expected = reference(q, keys, weights)
    for name, call in calls.items():
        actual = tuple(t.reshape(-1, k) for t in call())
        probe.check_topk(expected, lengths.reshape(-1), actual, k)
        probe.emit(case="P5", variant=name, correctness="pass")
    probe.measure("P5", calls, SimpleNamespace(warmup=5, samples=10, inner=20))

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
