"""Check P4 public semantics and compare complete calls to p80 and CANN."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

import p82_decode as candidate


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "todo/p40"))
from validate import probe, reference


def check_p4(q, keys, weights, live, expected):
    fast = candidate.indexer_fwd_v41_topk
    inputs = (q[0], keys[0], weights[0], live[0])
    first = fast(*inputs)
    probe.check_topk(expected, torch.tensor([2048]), first, 512)
    snapshot = tuple(t.cpu() for t in first)

    for count in (0, 1, 63, 64, 65, 511, 512, 513, 2047, 2048):
        live.fill_(count)
        result = fast(*inputs)
        probe.check_topk(expected, torch.tensor([count]), result, 512)
        for old, copy, new in zip(first, snapshot, result):
            assert old.data_ptr() != new.data_ptr()
            torch.testing.assert_close(old.cpu(), copy, rtol=0, atol=0)

    # All scores are tied. Ascending-index tie breaking must pick indices 0:512.
    zero = torch.zeros_like(weights)
    idx, val = fast(q[0], keys[0], zero[0], live[0])
    torch.testing.assert_close(idx.cpu(), torch.arange(512, dtype=torch.int32).view(1, 512))
    torch.testing.assert_close(val.cpu(), torch.zeros((1, 512)), rtol=0, atol=0)

    signed = -weights.abs()
    probe.check_topk(reference(q, keys, signed), torch.tensor([2048]),
                     fast(q[0], keys[0], signed[0], live[0]), 512)

    # 1 and 1+2^-12 round to the same BF16 key. The higher scores are all later.
    q_close = torch.zeros((1, 32, 128), dtype=torch.bfloat16)
    k_close = torch.zeros((2048, 128), dtype=torch.bfloat16)
    w_close = torch.zeros((1, 32), dtype=torch.float32)
    q_close[0, 0, 0] = q_close[0, 1, 1] = 1
    k_close[:, 0] = k_close[-512:, 1] = 1
    w_close[0, 0], w_close[0, 1] = 1, 2 ** -12
    idx, val = fast(q_close.npu(), k_close.npu(), w_close.npu(), live[0])
    torch.testing.assert_close(idx.cpu(), torch.arange(1536, 2048, dtype=torch.int32).view(1, 512))
    torch.testing.assert_close(val.cpu(), torch.full((1, 512), 1 + 2 ** -12), rtol=0, atol=0)
    probe.emit(case="P4", correctness="pass", live_lengths="pass", output_ownership="pass",
               signed="pass", ties="pass", bf16_collision="pass")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[f"P{i}" for i in range(1, 9)])
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    sys.modules["indexer_fwd_v41"] = candidate.base
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as bench

    _, batch, rows, original_length, ratio, _ = next(x for x in bench.CASES if x[0] == args.case)
    keys_count = original_length // ratio
    top = min(512, keys_count)
    q, keys, weights = bench.make_inputs(batch, rows, keys_count, ratio)
    q = bench.fp4_fake_quant(q)
    keys = bench.fp4_fake_quant(keys[:, :, 0, :])
    lengths = bench.visible_lens(rows, keys_count, ratio).repeat(batch, 1)
    live = lengths.npu()
    expected = reference(q, keys, weights)

    def call(mod):
        if batch == 1:
            return mod.indexer_fwd_v41_topk(q[0], keys[0], weights[0], live[0], topk=top)
        return mod.indexer_fwd_v41_topk_batched(q, keys, weights, live, topk=top)

    calls = {"p80_public": lambda: call(candidate.base), "p82_fused": lambda: call(candidate)}
    for name, fn in calls.items():
        actual = tuple(x.reshape(batch * rows, top) for x in fn())
        probe.check_topk(expected, lengths.flatten(), actual, top)
        probe.emit(case=args.case, variant=name, correctness="pass")
    if args.case == "P4":
        check_p4(q, keys, weights, live, expected)
        live.copy_(lengths)
        calls["p80_prepared"] = candidate.prepare_short_decode(q[0], keys[0], weights[0], live[0])
    calls["cann"] = bench.baseline_call(q, keys.unsqueeze(2), weights, batch, rows,
                                        keys_count, top, ratio, rows > 1)
    if args.reverse:
        calls = dict(reversed(list(calls.items())))
    probe.measure(args.case, calls, SimpleNamespace(warmup=8, samples=16, inner=20))


if __name__ == "__main__":
    main()
