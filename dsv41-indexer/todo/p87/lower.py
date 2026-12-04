"""Export both P3 kernels and require the p80 score topology plus compact selection."""

import argparse
import importlib.util
from pathlib import Path

import tilelang

from build import BASE, NAME


def lower(path, symbol):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    prim = getattr(mod, symbol).get_tir(4, 2048, 2048, 512, 28)
    return tilelang.lower(prim, target="ascend").kernel_source


def audit(asc):
    fixes = [line for line in asc.splitlines() if "asc_copy_l0c2ub(" in line]
    if not fixes or not all(", 128, 256, 128, 256, 0," in line and "asc_dual_dst_mode>(1)" in line
                            and "asc_quant_mode>(0)" in line and "* 16384)" in line for line in fixes):
        raise SystemExit("Unexpected FP32 Fixpipe geometry or UB slots")
    mmads = [line for line in asc.splitlines() if "asc_mmad(" in line]
    if not mmads or not all(", 256, 128, 128," in line and "* 32768)" in line for line in mmads):
        raise SystemExit("Unexpected MMAD geometry or L0C slots")
    l0b = [line for line in asc.splitlines() if "asc_copy_l12l0b(" in line]
    if not l0b or not all("key_l0 +" in line and "* 16384)" in line for line in l0b):
        raise SystemExit("Unexpected K L0B slots")


def audit_candidate(asc):
    if asc.count("simd_inst::chistv2(") != 4:
        raise SystemExit("Both AIV branches must emit coarse and refinement histograms")
    for sid in (0, 1):
        if f"simd_inst::vscatter(key_aiv{sid}," not in asc or f"valid_keys_aiv{sid}" not in asc:
            raise SystemExit(f"AIV{sid} must compact FP32 keys and use the compacted length")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, path, symbol in (
        ("p80", BASE, "_resident_prefill"),
        (NAME, args.sources / f"{NAME}.py", "_resident_prefill_p87"),
    ):
        asc = lower(path, symbol)
        (args.out / f"P3-{name}.asc").write_text(asc, encoding="utf-8")
        audit(asc)
        if name == NAME:
            audit_candidate(asc)
        print(f"{name}: ASC audit passed", flush=True)


if __name__ == "__main__":
    main()
