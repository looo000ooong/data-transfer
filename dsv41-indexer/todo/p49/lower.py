"""Save the generated Ascend C for one full prefill shape without NPU tensors."""
import argparse
import importlib.util
from pathlib import Path

import tilelang


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("case", choices=("P2", "P3"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--blk-n", type=int)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location(args.source.stem, args.source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows, batch = {"P2": (4096, 1), "P3": (2048, 4)}[args.case]
    tile = {} if args.blk_n is None else {"blk_n": args.blk_n}
    prim = mod._fused_kernel.get_tir(
        rows * batch, 2048, 512, cap=2048, rows_per_batch=rows, **tile
    )
    artifact = tilelang.lower(prim, target="ascend")
    args.out.write_text(artifact.kernel_source, encoding="utf-8")


if __name__ == "__main__":
    main()
