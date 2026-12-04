"""Export and check the planned FP32 M-split Fixpipe for each candidate."""

import argparse
import importlib.util
from pathlib import Path
import re

import tilelang

from build import BASE, VARIANTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sources = {"p80": BASE, **{name: args.sources / f"{name}.py" for name in VARIANTS}}
    for name, path in sources.items():
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        kernel = mod._resident_prefill if name == "p80" else mod._resident_prefill_p85
        prim = kernel.get_tir(4, 2048, 2048, 512, 28)
        asc = tilelang.lower(prim, target="ascend").kernel_source
        (args.out / f"P3-{name}.asc").write_text(asc, encoding="utf-8")
        width = VARIANTS.get(name, 128)
        fixes = [line for line in asc.splitlines() if "asc_copy_l0c2ub(" in line]
        if not fixes or not all(f", {width}, 256, {width}, 256, 0," in line
                                and "asc_dual_dst_mode>(1)" in line
                                and "__ubuf__ float*" in line for line in fixes):
            raise SystemExit(f"{name}: unexpected FP32 Fixpipe geometry")
        mmads = [line for line in asc.splitlines() if "asc_mmad(" in line]
        if not mmads or not all(f", 256, 128, {width}," in line for line in mmads):
            raise SystemExit(f"{name}: unexpected BF16 MMAD geometry")
        if name in VARIANTS:
            l0b = [line for line in asc.splitlines() if "asc_copy_l12l0b(" in line]
            if not l0b or not all(re.search(r"\(\(__cb__ bfloat16_t\*\)key_l0\),", line) for line in l0b):
                raise SystemExit(f"{name}: unexpected L0B pitch or slot count")
            if not all("((__cc__ float*)prod)," in line for line in mmads):
                raise SystemExit(f"{name}: unexpected L0C slot count")
        print(f"{name}: BF16 MMAD M256×N{width}×K128, FP32 M-split Fixpipe passed", flush=True)


if __name__ == "__main__":
    main()
