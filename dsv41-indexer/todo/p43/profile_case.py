"""Launch one frozen case under an external profiler."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from build import PROJECT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--case", choices=[f"P{i}" for i in range(1, 9)], required=True)
    parser.add_argument("--cann", action="store_true")
    parser.add_argument("--mstx", action="store_true")
    parser.add_argument("--logical-p1", action="store_true", help="pass the native 256-key P1 input")
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    import torch
    import torch_npu
    spec = importlib.util.spec_from_file_location("indexer_fwd_v41", args.source.resolve())
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as bench

    _, b, s, length, ratio, _ = next(row for row in bench.CASES if row[0] == args.case)
    n = length // ratio
    top = min(512, n)
    q, keys, weights = bench.make_inputs(b, s, n, ratio)
    q = bench.fp4_fake_quant(q)
    keys = bench.fp4_fake_quant(keys[:, :, 0, :])
    lens = bench.visible_lens(s, n, ratio).repeat(b, 1).npu()
    if args.cann:
        keys = keys.unsqueeze(2)
        mode = 3 if s > 1 else 0
        compress = ratio if s > 1 else 1
        residual = torch.full((b,), s % compress, dtype=torch.int32).npu() if compress > 1 else None
        meta = bench.c.lightning_indexer_metadata(
            bench.H, 1, bench.D, top, cmp_residual_k=residual, batch_size=b,
            max_seqlen_q=s, max_seqlen_k=n, layout_q="BSND", layout_k="BSND",
            mask_mode=mode, cmp_ratio=compress)

        def call():
            return bench.c.lightning_indexer(
                q, keys, weights, top, metadata=meta, cmp_residual_k=residual,
                max_seqlen_q=s, layout_q="BSND", layout_k="BSND",
                mask_mode=mode, cmp_ratio=compress, return_value=1)
    elif b == 1:
        key = keys[0]
        pad = (-n) % 512
        if pad and not (args.case == "P1" and args.logical_p1):
            key = torch.cat((key, key.new_zeros(pad, bench.D)))

        def call():
            return mod.indexer_fwd_v41_topk(q[0], key, weights[0], lens[0], topk=top)
    else:
        def call():
            return mod.indexer_fwd_v41_topk_batched(q, keys, weights, lens, topk=top)

    print(json.dumps(dict(case=args.case, source=str(args.source.resolve()),
                          sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                          cann=args.cann, warmup=args.warmup)), flush=True)
    for _ in range(args.warmup):
        result = call()
        torch.npu.synchronize()
        del result
    torch.npu.synchronize()

    if args.mstx:
        range_id = torch_npu.npu.mstx.range_start("harness_target")
        if type(range_id) is not int or range_id <= 0:
            raise RuntimeError("external profiler did not bind the MSTX range")
        try:
            result = call()
            torch.npu.synchronize()
        finally:
            torch_npu.npu.mstx.range_end(range_id)
    else:
        result = call()
        torch.npu.synchronize()
    print(json.dumps(dict(case=args.case, outputs=[list(x.shape) for x in result])), flush=True)


if __name__ == "__main__":
    main()
