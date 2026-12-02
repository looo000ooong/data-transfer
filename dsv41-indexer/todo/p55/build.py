"""Port the fused selector's lane-wise maximum to the standalone selector."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    control = (ROOT / "runs/p54-develop/sources/p50_hist_register.py").read_text(encoding="utf-8")
    start = control.index("def _topk_kernel(")
    end = control.index("def topk_tl(", start)
    selector = control[start:end]
    old = (
        "                                            macc = T.simd.vmax(macc, T.simd.vcmax(x))\n"
        '                                    T.simd.vsts(m_ub[0], macc, dist="ONEPT_B32", extent=1)\n'
    )
    new = (
        "                                            macc = T.simd.vmax(macc, x)\n"
        '                                    T.simd.vsts(m_ub[0], T.simd.vcmax(macc), dist="ONEPT_B32", extent=1)\n'
    )
    if selector.count(old) != 1:
        raise ValueError("standalone UB-resident max reduction did not match")
    candidate = control[:start] + selector.replace(old, new) + control[end:]
    out.mkdir(parents=True)
    for name, source in (("p50_hist_register", control), ("p55_decode_lane_max", candidate)):
        compile(source, name, "exec")
        (out / f"{name}.py").write_text(source, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
