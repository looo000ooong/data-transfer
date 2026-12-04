"""Export and audit P3 Fixpipe pitch, output type, and slot addresses."""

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


def instructions(asc, op):
    return [line for line in asc.splitlines() if op in line]


def audit(asc, pitch):
    fixes = instructions(asc, "asc_copy_l0c2ub(")
    copy_shape = f", 128, 256, {pitch}, 256, 0,"
    slot_elements = 128 * pitch
    if not fixes or not all(copy_shape in line and "asc_dual_dst_mode>(1)" in line
                            and "asc_quant_mode>(0)" in line and "__ubuf__ float*" in line
                            and f"* {slot_elements})" in line for line in fixes):
        raise SystemExit(f"Unexpected FP32 M-split Fixpipe pitch or UB slot spacing for {pitch}")
    mmads = instructions(asc, "asc_mmad(")
    if not mmads or not all(", 256, 128, 128," in line and "* 32768)" in line for line in mmads):
        raise SystemExit("Unexpected MMAD geometry or L0C slot spacing")
    k_copies = instructions(asc, "asc_copy_l12l0b(")
    if not k_copies or not all("key_l0 +" in line and "* 16384)" in line for line in k_copies):
        raise SystemExit("Unexpected K L0B slot spacing")
    loads = instructions(asc, "simd_inst::vlds_norm<float>")
    for sid in (0, 1):
        if not any(f"pair_aiv{sid} * {2 * pitch}" in line and f"* {slot_elements})" in line for line in loads):
            raise SystemExit(f"Unexpected AIV{sid} score input pitch or slot spacing")
    print(f"FP32 M-split Fixpipe pitch {pitch}, double slots for L0B/L0C/UB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, path, symbol, pitch in (
        ("p80", BASE, "_resident_prefill", 128),
        (NAME, args.sources / f"{NAME}.py", "_resident_prefill_p86", 144),
    ):
        asc = lower(path, symbol)
        (args.out / f"P3-{name}.asc").write_text(asc, encoding="utf-8")
        audit(asc, pitch)


if __name__ == "__main__":
    main()
