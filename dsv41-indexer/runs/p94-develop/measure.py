"""Check accuracy and paired timings for the complete p94 entry point."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

import indexer_fwd_v41 as candidate


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "todo/p40"))
from validate import probe, reference


def check_streams(q, keys, weights, expected):
    q_alt = -q
    k_alt = keys.flip(1).contiguous()
    w_alt = weights * 0.5
    expected_alt = reference(q_alt, k_alt, w_alt)
    device = q.device
    current = torch.npu.current_stream(device)
    streams = [torch.npu.Stream(device=device) for _ in range(2)]
    lens = [torch.tensor([count], dtype=torch.int32, device=device) for count in (32768, 30001)]
    cases = ((q, keys, weights, expected), (q_alt, k_alt, w_alt, expected_alt))
    queued = []
    live_scratch = []
    for ordinal, stream in enumerate(streams):
        stream.wait_stream(current)
        with torch.npu.stream(stream):
            live_scratch.append(candidate.workspace(device, stream.stream_id)[0].data_ptr())
            for case_id in (ordinal, 1 - ordinal):
                query, key, weight, ref = cases[case_id]
                length = lens[case_id]
                result = candidate.indexer_fwd_v41_topk(query[0], key[0], weight[0], length)
                queued.append((ref, length, result))
    assert live_scratch[0] != live_scratch[1]
    assert len({result[0].data_ptr() for _, _, result in queued}) == len(queued)
    assert len({result[1].data_ptr() for _, _, result in queued}) == len(queued)
    for stream in streams:
        current.wait_stream(stream)
    for ref, length, result in queued:
        probe.check_topk(ref, length.cpu(), result, 512)
    probe.emit(case="P7", same_stream_queued="pass", two_streams="pass", fresh_inputs="pass")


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

    calls = {"current": lambda: call(candidate.baseline), "p94_public": lambda: call(candidate)}
    if args.case in ("P6", "P7", "P8"):
        calls["p92_public"] = lambda: call(candidate.p92)
        calls["p94_fresh_arena"] = lambda: candidate.arena_topk(q[0], keys[0], weights[0], live[0], topk=top)
    for name, fn in calls.items():
        actual = tuple(x.reshape(batch * rows, top) for x in fn())
        probe.check_topk(expected, lengths.flatten(), actual, top)
        probe.emit(case=args.case, variant=name, correctness="pass")
    if args.case == "P7" and not args.reverse:
        first = calls["p94_public"]()
        saved = tuple(t.cpu() for t in first)
        for visible in (0, 1, 511, 512, 513, 4095, 4096, 4097, 28673, 32767, 32768):
            live.fill_(visible)
            actual = calls["p94_public"]()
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
        check_streams(q, keys, weights, expected)
        probe.emit(case="P7", live_lengths="pass", output_ownership="pass", ties="pass", signed="pass")
    calls["cann"] = bench.baseline_call(q, keys.unsqueeze(2), weights, batch, rows, n, top, ratio, rows > 1)
    if args.reverse:
        calls = dict(reversed(list(calls.items())))
    probe.measure(args.case, calls, SimpleNamespace(warmup=8, samples=16, inner=20))


if __name__ == "__main__":
    main()
