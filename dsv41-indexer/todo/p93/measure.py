"""Isolate allocation and input binding on the current and p92 P7 kernels."""

import argparse
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401


PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "todo/p40"))
from validate import probe, reference


def load(path, label):
    spec = importlib.util.spec_from_file_location(label, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reverse", action="store_true")
    mode.add_argument("--profile", choices=("current_bound", "p92_bound"))
    args = parser.parse_args()
    p92 = load(HERE.parent / "p92/indexer_fwd_v41.py", "p93_p92_entry")
    current = p92.baseline
    p80 = current.baseline.base.base
    sys.modules["indexer_fwd_v41"] = current
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as bench

    q, keys, weights = bench.make_inputs(1, 1, 32768, 1)
    q = bench.fp4_fake_quant(q)
    keys = bench.fp4_fake_quant(keys[:, :, 0, :])
    live = torch.full((1,), 32768, dtype=torch.int32, device=q.device)
    device = q.device
    q_public, k_public, w_public = q[0], keys[0], weights[0]
    q_bound, w_bound = q_public.view(32, 128), w_public.view(32)

    def outputs():
        ii = torch.empty((1, 512), dtype=torch.int32, device=device)
        return ii, torch.empty_like(ii, dtype=torch.float32)

    score, select = p80._long_decode_handles(device)
    current_work = torch.empty(32768, dtype=torch.float32, device=device)
    cur_idx, cur_val = outputs()
    current_row = current_work.view(1, 32768)

    def current_bound():
        score(q_public, k_public, w_public, current_work)
        select(current_row, cur_idx, cur_val, live)
        return cur_idx, cur_val

    if args.profile == "current_bound":
        current_bound()
        torch.npu.synchronize()
        return

    fused = p92.launch(device)
    scratch = torch.empty(32768, dtype=torch.float32, device=device)
    cand_ids = torch.empty((8, 512), dtype=torch.int32, device=device)
    cand_vals = torch.empty_like(cand_ids, dtype=torch.float32)
    arguments = (q_bound, k_public, w_bound, live, scratch, scratch,
                 cand_ids, cand_vals, cand_ids.view(1, 4096), cand_vals.view(1, 4096))
    p92_idx, p92_val = outputs()

    def fused_bound():
        fused(*arguments, p92_idx, p92_val)
        return p92_idx, p92_val

    if args.profile == "p92_bound":
        fused_bound()
        torch.npu.synchronize()
        return

    def fused_reuse_work():
        ii, vv = outputs()
        fused(*arguments, ii, vv)
        return ii, vv

    public_inputs = (q_public, k_public, w_public, live)
    calls = {
        "current_public": lambda: current.indexer_fwd_v41_topk(*public_inputs),
        "current_bound": current_bound,
        "p92_public": lambda: p92.indexer_fwd_v41_topk(*public_inputs),
        "p92_reuse_work": fused_reuse_work,
        "p92_bound": fused_bound,
    }
    expected = reference(q, keys, weights)
    for name, call in calls.items():
        for count in (32768, 30001):
            live.fill_(count)
            probe.check_topk(expected, torch.tensor([count]), call(), 512)
        probe.emit(case="P7", variant=name, correctness="pass", live_lengths="pass")
    saved = fused_reuse_work()
    snapshot = tuple(x.cpu() for x in saved)
    live.fill_(32768)
    new = fused_reuse_work()
    for old, copy, result in zip(saved, snapshot, new):
        assert old.data_ptr() != result.data_ptr()
        torch.testing.assert_close(old.cpu(), copy, atol=0, rtol=0)
    probe.emit(case="P7", variant="p92_reuse_work", output_ownership="pass")

    calls["cann"] = bench.baseline_call(q, keys.unsqueeze(2), weights, 1, 1, 32768, 512, 1, False)
    if args.reverse:
        calls = dict(reversed(list(calls.items())))
    probe.measure("P7", calls, SimpleNamespace(warmup=8, samples=16, inner=20))


if __name__ == "__main__":
    main()
