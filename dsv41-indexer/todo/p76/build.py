"""Replace the P2/P3 float histogram with exact rank selection on FP32 keys."""

import argparse
from pathlib import Path
from textwrap import indent


TASK = Path(__file__).resolve().parent
BASE = "p70_p2_n256_stage3"
CANDIDATE = "p76_exact_radix"
SOURCE = TASK.parents[1] / "runs/p75-develop/sources" / f"{BASE}.py"


def build(output):
    source = SOURCE.read_text(encoding="utf-8")
    start = source.index("def _fused_kernel(")
    end = source.index("_split_single =", start)
    fused = source[start:end]
    if "n <= 32768" not in fused or "scan = True" not in fused:
        raise ValueError("Unexpected prefill selector")
    old = fused.index("                                # ---------------- pass 1: max")
    kept = fused.index("                                # pass A: count", old)
    exact = indent((TASK / "selector.txt").read_text(encoding="utf-8"), " " * 32)
    fused = fused[:old] + exact + fused[kept:]
    fused = fused.replace('                    cum_ub = T.alloc_shared((128,), "uint16")',
                          '                    key_ub = T.alloc_shared((n,), "uint32")', 1)
    for line in ('m_ub', 's_ub', 'hi_ub', 'inv_ub', 'b_ub', 'cv_ub', 'cif_ub'):
        fused = "".join(row for row in fused.splitlines(keepends=True)
                        if not row.lstrip().startswith(f"{line} = T.alloc_shared("))
    fused = fused.replace('T.simd.vld(cv_ub[c * 64], dist="NORM")',
                          'T.simd.vld(a_ub[rnd, c * 64], dist="NORM")')
    fused = fused.replace('T.simd.vld(cif_ub[c * 64], dist="NORM")',
                          'T.simd.vcvt(T.simd.vci(c * 64, "int32"), "float32")')
    candidate = source[:start] + fused + source[end:]
    compile(candidate, CANDIDATE, "exec")
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{BASE}.py").write_bytes(SOURCE.read_bytes())
    (output / f"{CANDIDATE}.py").write_text(candidate, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
