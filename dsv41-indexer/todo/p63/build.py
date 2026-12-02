"""Generate two isolated changes to the standalone and fused selector."""
import argparse
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    source = (ROOT / "runs/p62-develop/sources/p60_long_decode_fast.py").read_text(encoding="utf-8")
    if len(re.findall(r"\bhi_ub\b", source)) != 6:
        raise ValueError("expected two upper-bound allocations and four writes")
    no_hi, count = re.subn(
        r"^ +(?:hi_ub = T\.alloc_shared|T\.simd\.vsts\(hi_ub\[|hin = T\.simd\.vadd)[^\n]*\n",
        "", source, flags=re.MULTILINE,
    )
    if count != 8 or "hi_ub" in no_hi:
        raise ValueError("upper bound removal failed")
    old = "ivn = T.simd.vdiv(T.simd.vdup(T.float32(127.0), \"float32\"), step)"
    new = "ivn = T.simd.vmuls(iv, T.float32(127.0))"
    if source.count(old) != 2:
        raise ValueError("expected one refinement scale update per selector")
    out.mkdir(parents=True)
    for name, code in (("p60_long_decode_fast", source), ("p63_no_hi_store", no_hi),
                       ("p63_refine_mul_scale", source.replace(old, new))):
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
