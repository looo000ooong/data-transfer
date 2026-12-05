"""Measure current P7, input binding, and the same-value-contract CANN path."""

from pathlib import Path
import sys
from types import SimpleNamespace

import torch


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "todo/p40"))
from validate import probe, reference


def main():
    base = probe.load(PROJECT / "runs/p80-develop/sources/p80_live_qresident.py", "p80")
    sys.modules["indexer_fwd_v41"] = base
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as bench

    q, keys, weights = bench.make_inputs(1, 1, 32768, 1)
    q = bench.fp4_fake_quant(q)
    keys = bench.fp4_fake_quant(keys[:, :, 0, :])
    expected = reference(q, keys, weights)
    q_fixed, keys_fixed, weights_fixed = q[0], keys[0], weights[0]
    live = torch.full((1,), 32768, dtype=torch.int32, device=q.device)
    score, select = base._long_decode_handles(q.device)

    def bound():
        logits = torch.empty((1, 32768), dtype=torch.float32, device=q.device)
        indices = torch.empty((1, 512), dtype=torch.int32, device=q.device)
        values = torch.empty_like(indices, dtype=torch.float32)
        score(q_fixed, keys_fixed, weights_fixed, logits.view(-1))
        select(logits, indices, values, live)
        return indices, values

    calls = {
        "current": lambda: base.indexer_fwd_v41_topk(q_fixed, keys_fixed, weights_fixed, live),
        "bound": bound,
        "cann": bench.baseline_call(q, keys.unsqueeze(2), weights, 1, 1, 32768, 512, 1, False),
    }
    first = bound()
    saved = tuple(t.cpu() for t in first)
    for length in (32768, 30001):
        live.fill_(length)
        counted = torch.tensor([length])
        probe.check_topk(expected, counted, calls["current"](), 512)
        result = bound()
        probe.check_topk(expected, counted, result, 512)
        for old, new, copy in zip(first, result, saved):
            assert old.data_ptr() != new.data_ptr()
            torch.testing.assert_close(old.cpu(), copy, atol=0, rtol=0)
    live.fill_(32768)
    probe.emit(case="P7", precision="pass", live_lengths="pass", ownership="pass")
    config = SimpleNamespace(warmup=8, samples=16, inner=20)
    for label, order in (("a", calls), ("b", dict(reversed(list(calls.items()))))):
        probe.measure(f"P7-{label}", order, config)


if __name__ == "__main__":
    main()
