"""Generate P3 with two coarse radix passes and original FP32 refinement."""

import argparse
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
BASE = PROJECT / "runs/p80-develop/sources/p80_live_qresident.py"
P88 = PROJECT / "runs/p88-develop/sources/p88_hist_quota.py"
NAME = "p90_radix7"


def build(out):
    source = P88.read_text(encoding="utf-8")
    start = source.index("def bucket_radix(")
    end = source.index("\n\n@T.macro", start)
    radix = source[start:end]
    for old, new in (
        ('    digit_mask = T.simd.vdup(T.uint32(63), "uint32", full)',
         '    bits = 7 if digit_start == 0 else 6\n'
         '    digit_mask = T.simd.vdup(T.uint32((1 << bits) - 1), "uint32", full)'),
        ("    for digit in T.serial(3):\n        shift = 30 - (digit + digit_start) * 6\n"
         "        lower = T.simd.vshls(prefix, 6)",
         "    for digit in T.serial(2 if digit_start == 0 else 3):\n"
         "        shift = (25 if digit_start == 0 else 12) - digit * bits\n"
         "        lower = T.simd.vshls(prefix, bits)"),
        ("            bucket = T.simd.vadds(T.simd.vand(shifted, digit_mask), T.uint32(1))",
         "            bucket = T.simd.vand(shifted, digit_mask)\n"
         "            if digit_start != 0:\n"
         "                bucket = T.simd.vadds(bucket, T.uint32(1))"),
        ("        prefix = T.simd.vadd(lower, T.simd.vsub(index, one32))",
         "        if digit_start == 0:\n"
         "            prefix = T.simd.vadd(lower, index)\n"
         "        else:\n"
         "            prefix = T.simd.vadd(lower, T.simd.vsub(index, one32))"),
    ):
        if radix.count(old) != 1:
            raise ValueError(f"p88 radix source changed around {old!r}")
        radix = radix.replace(old, new, 1)
    candidate = (source[:start] + radix + source[end:]).replace("_resident_prefill_p88", "_resident_prefill_p90")
    compile(candidate, NAME, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{NAME}.py").write_text(candidate, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
