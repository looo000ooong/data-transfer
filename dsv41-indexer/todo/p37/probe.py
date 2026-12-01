import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import time

import torch
import torch_npu


BASE = Path(__file__).resolve().parents[2] / "delivery" / "indexer_fwd_v41.py"
CASES = {"P2": (1, 4096, 2, 16), "P3": (4, 2048, 1, 8)}
N, K, H, D = 2048, 512, 32, 128


def emit(**record):
    print(json.dumps(record), flush=True)


def load(path, label):
    path = path.resolve()
    spec = importlib.util.spec_from_file_location(f"p37_{label}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    emit(label=label, source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return mod


def measure(case, calls, args):
    for fn in calls.values():
        for _ in range(args.warmup):
            fn()
    torch.npu.synchronize()
    samples = {name: [] for name in calls}
    for r in range(args.samples):
        order = list(calls.items())
        if r % 2:
            order.reverse()
        for name, fn in order:
            start = time.perf_counter()
            for _ in range(args.inner):
                fn()
            torch.npu.synchronize()
            samples[name].append((time.perf_counter() - start) * 1e6 / args.inner)
    for name, times in samples.items():
        emit(case=case, variant=name, p50_us=statistics.median(times),
             p90_us=sorted(times)[math.ceil(0.9 * len(times)) - 1], samples_us=times,
             calls_per_sample=args.inner, warmup=args.warmup)


def check_topk(logits, lengths, result, k):
    idx, vals = (tensor.cpu() for tensor in result)
    for row, visible in enumerate(lengths.tolist()):
        count = min(visible, k)
        actual = idx[row, :count].long()
        assert bool(((actual >= 0) & (actual < visible)).all()), f"invalid index row={row}"
        assert bool((actual[1:] > actual[:-1]).all()), f"unordered or duplicate index row={row}"
        assert bool((idx[row, count:] == -1).all()), f"invalid slot row={row}"
        assert bool(torch.isneginf(vals[row, count:]).all()), f"invalid value padding row={row}"
        expected = logits[row, :visible].topk(count).values
        torch.testing.assert_close(vals[row, :count], logits[row, actual], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(vals[row, :count].sort(descending=True).values, expected,
                                   atol=1e-5, rtol=1e-5)


def score(case, mods, args):
    bsz, rows, ratio, groups = CASES[case]
    q = torch.randn(bsz * rows, H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(bsz * N, D, dtype=torch.bfloat16).npu()
    w = torch.rand(bsz * rows, H, dtype=torch.float32).npu()
    vis = ((torch.arange(1, rows + 1, dtype=torch.int32) // ratio).repeat(bsz)).npu()
    cols = torch.arange(N, device=vis.device)
    keep = cols[None, :] < vis[:, None]
    calls, outputs = {}, {}
    variants = [("p36-dense", mods["p36"], 0)]
    variants.extend((name, mod, 1) for name, mod in mods.items())
    for name, mod, skip in variants:
        out = torch.full((bsz * rows * N,), float("nan"), device=q.device)
        fn = mod._score_kernel_big(H, D, 512, mod.NUM_BLOCKS, 128, groups, 2, rows, N, bsz, skip)
        calls[name] = lambda fn=fn, out=out: fn(q, k, w, vis, out)
        outputs[name] = out.reshape(bsz * rows, N)
        calls[name]()
    ref = outputs["p36-dense"][keep]
    for name, out in outputs.items():
        torch.testing.assert_close(out[keep], ref, atol=1e-4, rtol=1e-5)
        emit(case=case, variant=name, max_abs_error=(out[keep] - ref).abs().max().item())
    measure(case, calls, args)


def topk(case, mods, args):
    bsz, rows, ratio, _ = CASES[case]
    logits = torch.rand(bsz * rows, N, dtype=torch.float32)
    lengths = (torch.arange(1, rows + 1, dtype=torch.int32) // ratio).repeat(bsz)
    device_logits, device_lengths = logits.npu(), lengths.npu()
    edges = torch.tensor([0, 1, 63, 64, 65, 511, 512, 513, 2047, 2048], dtype=torch.int32)
    edge_logits = logits[:len(edges)].contiguous()
    edge_device_logits, edge_device_lengths = edge_logits.npu(), edges.npu()
    calls = {}
    for name, mod in mods.items():
        for _ in range(2):
            check_topk(edge_logits, edges, mod.topk_tl(edge_device_logits, K, edge_device_lengths, scan=True), K)
        calls[name] = lambda mod=mod: mod.topk_tl(device_logits, K, device_lengths, scan=True)
        check_topk(logits, lengths, calls[name](), K)
        emit(case=case, variant=name, correctness="pass")
    measure(case, calls, args)


def contract(mod):
    failures = []
    for name, width, lengths, mask, weight_sign in (
        ("nonmonotone", 2048, [1024, 1] + [1] * 62, True, 1),
        ("unmasked_logical_width", 513, [1] * 64, False, 1),
        ("negative_scores", 513, [513] * 64, True, -1),
    ):
        rows = len(lengths)
        q = torch.randn(1, rows, H, D, dtype=torch.bfloat16).npu()
        k = torch.randn(1, width, D, dtype=torch.bfloat16).npu()
        w = weight_sign * torch.rand(1, rows, H).npu()
        lens = torch.tensor([lengths], dtype=torch.int32).npu()
        dense = mod.indexer_fwd_v41_batched(q, k, w, lens, apply_mask=False)[0, :, :width].cpu()
        expected_lengths = lens.cpu()[0] if mask else torch.full((rows,), width, dtype=torch.int32)
        result = mod.indexer_fwd_v41_topk_batched(q, k, w, lens, topk=K, apply_mask=mask)
        try:
            check_topk(dense, expected_lengths, tuple(t[0] for t in result), K)
        except AssertionError as error:
            failures.append(name)
            emit(check=name, status="fail", detail=str(error))
        else:
            emit(check=name, status="pass")
    return bool(failures)


def main():
    parser = argparse.ArgumentParser(description="p37 Ascend Indexer A/B probes")
    parser.add_argument("mode", choices=("score", "topk", "contract"))
    parser.add_argument("--baseline", type=Path, default=BASE)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--inner", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    if min(args.samples, args.inner, args.warmup) < 1:
        parser.error("samples, inner and warmup must be positive")
    torch.manual_seed(37)
    emit(mode=args.mode, torch=torch.__version__, torch_npu=getattr(torch_npu, "__version__", None), seed=37)
    mods = {"p36": load(args.baseline, "p36")}
    if args.candidate:
        mods["candidate"] = load(args.candidate, "candidate")
    if args.mode == "contract":
        return int(contract(mods.get("candidate", mods["p36"])))
    run = score if args.mode == "score" else topk
    for case in (args.case,) if args.case else CASES:
        run(case, mods, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
