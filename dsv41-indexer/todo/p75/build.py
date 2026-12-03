"""Generate a single-variable prefill epilogue candidate."""

import argparse
from pathlib import Path


BASE = "p70_p2_n256_stage3"
VARIANT = "p75_vmula"
SOURCE = Path(__file__).resolve().parents[2] / "runs/p74-develop/sources" / f"{BASE}.py"
OLD = '''                                                accv[c] = T.simd.vadd(
                                                    accv[c],
                                                    T.simd.vmuls(T.simd.vrelu(xr, full), wb[qi, j], full),
                                                    full,
                                                )'''
NEW = '''                                                T.simd.vmula(accv[c], T.simd.vrelu(xr, full), weight, full)'''
LOOP = '''                                        for j in T.serial(h):
                                            for c in T.unroll(nchunk):
                                                xr = T.simd.vld(lg[qi * h + j, c * VL])'''


def build(output):
    source = SOURCE.read_text(encoding="utf-8")
    if source.count(OLD) != 1 or source.count(LOOP) != 1:
        raise ValueError("Expected one matching prefill epilogue")
    with_weight = LOOP.replace("                                            for c", "                                            weight = T.simd.vdup(wb[qi, j], 'float32', full)\n                                            for c")
    candidate = source.replace(LOOP, with_weight).replace(OLD, NEW)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{BASE}.py").write_bytes(SOURCE.read_bytes())
    compile(candidate, VARIANT, "exec")
    (output / f"{VARIANT}.py").write_text(candidate, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
