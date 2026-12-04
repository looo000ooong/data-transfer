"""Compare p79, p80 and CANN on the canonical P3 contract."""

import argparse
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace


PROJECT = Path(__file__).resolve().parents[2]
SOURCES = {
    "p79": PROJECT / "runs/p79-develop/sources/p79_bf16_qresident.py",
    "p80": PROJECT / "runs/p80-develop/sources/p80_live_qresident.py",
}


def lower(out):
    import tilelang

    print(tilelang.__file__, flush=True)
    for name, path in SOURCES.items():
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        prim = (mod.prefill_kernel(4, 2048, 2048, 1, 512, 28) if name == "p79"
                else mod._resident_prefill.get_tir(4, 2048, 2048, 512, 28))
        artifact = tilelang.lower(prim, target="ascend")
        (out / f"P3-{name}.asc").write_text(artifact.kernel_source, encoding="utf-8")


def run(args):
    import torch

    sys.path.insert(0, str(PROJECT / "todo/p40"))
    from validate import probe, reference

    names = (args.profile,) if args.profile else (*SOURCES, "cann")
    load_names = ({"p80"} | set(names)) & SOURCES.keys()
    mods = {name: probe.load(SOURCES[name], name) for name in sorted(load_names)}
    sys.modules["indexer_fwd_v41"] = mods["p80"]
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as bench

    q, keys, weights = bench.make_inputs(4, 2048, 2048, 1)
    q = bench.fp4_fake_quant(q)
    keys = bench.fp4_fake_quant(keys[:, :, 0, :])
    lengths = bench.visible_lens(2048, 2048, 1).repeat(4, 1)
    live = lengths.npu()
    calls = {}
    for name in names:
        if name == "cann":
            calls[name] = bench.baseline_call(q, keys.unsqueeze(2), weights, 4, 2048, 2048, 512, 1, True)
        else:
            calls[name] = lambda mod=mods[name]: mod.indexer_fwd_v41_topk_batched(q, keys, weights, live)

    if args.profile:
        calls[args.profile]()
        torch.npu.synchronize()
        return

    expected = reference(q, keys, weights)
    for name in SOURCES:
        result = tuple(t.reshape(-1, 512) for t in calls[name]())
        probe.check_topk(expected, lengths.flatten(), result, 512)
        probe.emit(case="P3", variant=name, correctness="pass")
    if args.reverse:
        calls = dict(reversed(list(calls.items())))
    probe.measure("P3", calls, SimpleNamespace(warmup=8, samples=16, inner=20))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lower", type=Path)
    mode.add_argument("--profile", choices=(*SOURCES, "cann"))
    mode.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.lower:
        args.lower.mkdir(parents=True, exist_ok=True)
        lower(args.lower)
    else:
        run(args)


if __name__ == "__main__":
    main()
