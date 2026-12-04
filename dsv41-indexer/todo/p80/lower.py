"""Export the exact P2 or P3 candidate ASC without creating NPU tensors."""

import argparse
import importlib.util
from pathlib import Path

import tilelang


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("shape", choices=("P2", "P3"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(args.source.stem, args.source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    batch, rows = (1, 4096) if args.shape == "P2" else (4, 2048)
    prim = module._resident_prefill.get_tir(batch, rows, 2048, 512, 28)
    args.output.write_text(tilelang.lower(prim, target="ascend").kernel_source, encoding="utf-8")


if __name__ == "__main__":
    main()
