"""Save the standalone top-k Ascend C for a decode case."""
import argparse
import importlib.util
from pathlib import Path

import tilelang


def main():
    cases = {"P4": (1, 2048), "P5": (16, 2048), "P6": (1, 32768),
             "P7": (1, 32768), "P8": (1, 32768)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("case", choices=cases)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location(args.source.stem, args.source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows, n = cases[args.case]
    prim = mod._topk_kernel.get_tir(rows, n, 512, 56, mod.CAP, mod.NL, 512, 0)
    artifact = tilelang.lower(prim, target="ascend")
    args.out.write_text(artifact.kernel_source, encoding="utf-8")


if __name__ == "__main__":
    main()
