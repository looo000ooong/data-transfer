"""Measure explicit binding, check real in-place updates and output ownership."""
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
    if batch == 1:
        public = mod.indexer_fwd_v41_topk
        inputs = q[0], keys[0], weights[0], live[0]
    else:
        public = mod.indexer_fwd_v41_topk_batched
        inputs = q, keys, weights, live

    plan = mod.prepare_short_decode(*inputs)
    first = tuple(t.reshape(batch, 512) for t in plan())
    snapshot = tuple(t.cpu() for t in first)
    probe.check_topk(expected, lengths.flatten(), first, 512)
    lengths[:, 0] = 1500 - torch.arange(batch, dtype=torch.int32)
    live.copy_(lengths)
    updated = tuple(t.reshape(batch, 512) for t in plan())
    probe.check_topk(expected, lengths.flatten(), updated, 512)
    for old, preserved, new in zip(first, snapshot, updated):
        assert old.data_ptr() != new.data_ptr()
        torch.testing.assert_close(old.cpu(), preserved, rtol=0, atol=0)
    live.fill_(2048)
    probe.emit(case=args.case, variant="prepared", correctness="pass",
               output_ownership="pass", live_lengths="pass")

    meta = bench.c.lightning_indexer_metadata(
        bench.H, 1, bench.D, 512, batch_size=batch, max_seqlen_q=1, max_seqlen_k=2048,
        layout_q="BSND", layout_k="BSND", mask_mode=0, cmp_ratio=1,
    )
    cann_keys = keys.unsqueeze(2)

    def cann():
        return bench.c.lightning_indexer(
            q, cann_keys, weights, 512, metadata=meta, max_seqlen_q=1,
            layout_q="BSND", layout_k="BSND", mask_mode=0, cmp_ratio=1, return_value=1,
        )

    probe.measure(args.case, {"public": lambda: public(*inputs), "prepared": plan, "cann": cann},
                  SimpleNamespace(warmup=5, samples=12, inner=20))


if __name__ == "__main__":
    main()
