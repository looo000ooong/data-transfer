"""Pair p91 and p92 on identical precomputed FP32 score rows."""

import argparse
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("--lower", type=Path)
    args = parser.parse_args()
    import tilelang

    files = [args.sources / f"{name}.py" for name in ("p91_long_sharded", "p92_long_radix8")]
    kernels = {}
    for path in files:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        kernels[path.stem] = mod.selector_kernel()
    if args.lower:
        for name, kernel in kernels.items():
            asc = tilelang.lower(kernel, target="ascend").kernel_source
            (args.lower / f"4K-{name}.asc").write_text(asc, encoding="utf-8")
        return

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p37"))
    import probe

    calls = {}
    gen = torch.Generator().manual_seed(92)
    workloads = {
        "random": torch.randn((1, 4096), generator=gen),
        "near_ties": (1 + (torch.arange(4096) % 128) * 2 ** -21).view(1, 4096),
        "ties": torch.zeros((1, 4096)),
    }
    inputs = {name: row.npu() for name, row in workloads.items()}
    live = torch.full((1,), 4096, dtype=torch.int32).npu()
    for name, kernel in kernels.items():
        launch = tilelang.compile(kernel, target="ascend")
        indices = torch.empty((1, 512), dtype=torch.int32, device=live.device)
        values = torch.empty_like(indices, dtype=torch.float32)
        for kind, row in workloads.items():
            def call(fn=launch, data=inputs[kind], oi=indices, ov=values):
                fn(data, live, oi, ov)

            call()
            expect = row.argsort(dim=1, descending=True, stable=True)[:, :512].sort(1).values
            torch.testing.assert_close(indices.cpu(), expect.to(torch.int32))
            torch.testing.assert_close(values.cpu(), row.gather(1, expect), rtol=0, atol=0)
            probe.emit(case=kind, variant=name, correctness="pass")
            calls.setdefault(kind, {})[name] = call
    for kind, pair in calls.items():
        probe.measure(f"4K-{kind}", pair, SimpleNamespace(warmup=8, samples=16, inner=30))


if __name__ == "__main__":
    main()
