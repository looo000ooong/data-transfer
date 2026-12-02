"""Capture one variant's lowering without allocating device tensors."""
import argparse
from pathlib import Path
import sys

from run import PROJECT

sys.path.insert(0, str(PROJECT / "todo/p37"))
import probe
import tilelang
import tvm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=["small", "P2", "P3"], default="small")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mod = probe.load(args.source, args.source.stem)
    rows, batch, blocks = {"small": (64, 1, 4), "P2": (4096, 1, 28),
                           "P3": (2048, 4, 28)}[args.case]

    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, ir, info):
            if info.name in ("tl.AutoSchedule", "tl.InsertSync", "tl.MaterializeMultiBuffer",
                             "tl.LowerScheduledTIR"):
                (args.out / f"{info.name}.tir").write_text(ir.script(), encoding="utf-8")

    with tvm.transform.PassContext(instruments=[Capture()]):
        prim = mod._fused_kernel.get_tir(rows * batch, 2048, 512, cap=2048,
                                        num_blocks=blocks, rows_per_batch=rows)
        artifact = tilelang.lower(prim, target="ascend")
    (args.out / "kernel.asc").write_text(artifact.kernel_source, encoding="utf-8")


if __name__ == "__main__":
    main()
