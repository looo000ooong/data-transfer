"""Validate P5 and compare the public p82, p83, prepared p80, and CANN calls."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

import p83_decode as candidate


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "todo/p40"))
from validate import probe, reference


def check_p5(q, keys, weights, live, expected):
    fast = candidate.indexer_fwd_v41_topk_batched
    lengths = torch.tensor([0, 1, 63, 64, 65, 127, 128, 255, 256, 511, 512, 513, 1023, 1024, 2047, 2048],
                           dtype=torch.int32)
    snapshot = fast(q, keys, weights, live)
    saved = tuple(x.cpu() for x in snapshot)
    for current in (lengths, lengths.flip(0)):
        live.copy_(current.view(16, 1))
        result = fast(q, keys, weights, live)
        probe.check_topk(expected, current, tuple(x.view(16, 512) for x in result), 512)
        for old, copy, new in zip(snapshot, saved, result):
            assert old.data_ptr() != new.data_ptr()
            torch.testing.assert_close(old.cpu(), copy, rtol=0, atol=0)

    live.fill_(2048)
    signed = -weights.abs()
    full = live.cpu().flatten()
    probe.check_topk(reference(q, keys, signed), full,
                     tuple(x.view(16, 512) for x in fast(q, keys, signed, live)), 512)
    ix, val = fast(q, keys, torch.zeros_like(weights), live)
    torch.testing.assert_close(ix.cpu().view(16, 512), torch.arange(512, dtype=torch.int32).expand(16, 512))
    torch.testing.assert_close(val.cpu(), torch.zeros((16, 1, 512)), atol=0, rtol=0)

    # Every batch row has a different FP32 score. The two score classes tie in BF16.
    q_close = torch.zeros_like(q, device="cpu")
    k_close = torch.zeros_like(keys, device="cpu")
    w_close = torch.zeros_like(weights, device="cpu")
    q_close[:, 0, 0, 0] = q_close[:, 0, 1, 1] = 1
    k_close[:, :, 0] = k_close[:, -512:, 1] = 1
    row_scores = torch.arange(1, 17, dtype=torch.float32)
    w_close[:, 0, 0], w_close[:, 0, 1] = row_scores, 2 ** -12
    ix, val = fast(q_close.npu(), k_close.npu(), w_close.npu(), live)
    torch.testing.assert_close(ix.cpu().view(16, 512),
                               torch.arange(1536, 2048, dtype=torch.int32).expand(16, 512))
    torch.testing.assert_close(val.cpu().view(16, 512),
                               (row_scores[:, None] + 2 ** -12).expand(16, 512), atol=0, rtol=0)
    probe.emit(case="P5", correctness="pass", live_lengths="pass", output_ownership="pass",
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

    calls = {"p82_public": lambda: call(candidate.base), "p83_public": lambda: call(candidate)}
    for name, fn in calls.items():
        actual = tuple(x.reshape(batch * rows, top) for x in fn())
        probe.check_topk(expected, lengths.flatten(), actual, top)
        probe.emit(case=args.case, variant=name, correctness="pass")
    if args.case == "P5":
        check_p5(q, keys, weights, live, expected)
        live.copy_(lengths)
        calls["p80_prepared"] = candidate.prepare_short_decode(q, keys, weights, live)
    elif args.case == "P4":
        calls["p80_public"] = lambda: call(candidate.base.base)
        calls["p80_prepared"] = candidate.prepare_short_decode(q[0], keys[0], weights[0], live[0])
    calls["cann"] = bench.baseline_call(q, keys.unsqueeze(2), weights, batch, rows,
                                        keys_count, top, ratio, rows > 1)
    if args.reverse:
        calls = dict(reversed(list(calls.items())))
    probe.measure(args.case, calls, SimpleNamespace(warmup=8, samples=16, inner=20))


if __name__ == "__main__":
    main()
