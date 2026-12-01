"""Measure pinned p37 and one candidate on identical prepared harness inputs."""
import argparse
import sys
from pathlib import Path

from variants import PROJECT

sys.path.insert(0, str(PROJECT / "todo" / "p37"))
import probe
import torch


def run(args):
    base = probe.load(args.baseline, "p37")
    candidate = probe.load(args.candidate, "candidate")
    # bench_spec imports the public entry points at import time.
    sys.modules["indexer_fwd_v41"] = base
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as spec

    for case, batch, rows, length, ratio, _ in spec.CASES:
        if case not in args.cases:
            continue
        width = length // ratio
        top = min(width, 512)
        q, k, w = spec.make_inputs(batch, rows, width, ratio)
        q = spec.fp4_fake_quant(q)
        k = spec.fp4_fake_quant(k[:, :, 0, :])
        lens = spec.visible_lens(rows, width, ratio).repeat(batch, 1).npu()
        _, _, cann = spec.run_baseline(q, k.unsqueeze(2), w, batch, rows, width, top, ratio, rows > 1)
        probe.emit(case=case, cann_amort_us=cann)
        if batch == 1:
            k1 = k[0]
            pad = (-width) % 512
            if pad:
                k1 = torch.cat((k1, k1.new_zeros(pad, spec.D)), dim=0)
            def forward(mod):
                return mod.indexer_fwd_v41_topk(q[0], k1, w[0], lens[0], topk=top)
        else:
            def forward(mod):
                return mod.indexer_fwd_v41_topk_batched(q, k, w, lens, topk=top)

        calls = {"p37": lambda: forward(base), "candidate": lambda: forward(candidate)}
        # Verify selected values, index order and kth-boundary membership from
        # independent dense score output, including ties and invalid slots.
        dense = base.indexer_fwd_v41_batched(q, k, w, lens, apply_mask=False)
        dense = dense[:, :, :width].reshape(batch * rows, width).cpu()
        for name, fn in calls.items():
            idx, val = fn()
            probe.check_topk(dense, lens.reshape(-1).cpu(),
                             (idx.reshape(-1, top), val.reshape(-1, top)), top)
            probe.emit(case=case, variant=name, correctness="pass")
        probe.measure(case, calls, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    all_cases = [f"P{i}" for i in range(1, 9)]
    parser.add_argument("--cases", nargs="+", choices=all_cases, default=all_cases)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--inner", type=int, default=10)
    run(parser.parse_args())
