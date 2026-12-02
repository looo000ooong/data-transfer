"""Lower sharded selector and merge to Ascend C without a device."""
import argparse
import importlib.util
from pathlib import Path

import tilelang


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shards", type=int, choices=(2, 4, 8), required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(args.source.stem, args.source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows, columns in (("local", args.shards, 32768 // args.shards),
                                ("merge", 1, args.shards * 512)):
        prim = mod._topk_kernel.get_tir(rows, columns, 512, 56, mod.CAP, mod.NL, 512, 0)
        artifact = tilelang.lower(prim, target="ascend")
        (args.out / f"{args.shards}-{name}.asc").write_text(artifact.kernel_source, encoding="utf-8")


if __name__ == "__main__":
    main()
