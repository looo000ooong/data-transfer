"""Hoist the fused score's per-group lengths load out of the K tile loop."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    control = (ROOT / "runs/p60-develop/sources/p60_long_decode_fast.py").read_text(encoding="utf-8")
    old = (
        "                    for kt in T.Pipelined(nt, num_stages=2):\n"
        "                        if kt * blk_n < T.max(T.max(cl[im0], cl[im0+1]), T.max(cl[im0+2], cl[im0+3])):\n"
    )
    new = (
        '                    group_max = T.alloc_var("int32")\n'
        "                    group_max = T.max(T.max(cl[im0], cl[im0+1]), T.max(cl[im0+2], cl[im0+3]))\n"
        "                    for kt in T.Pipelined(nt, num_stages=2):\n"
        "                        if kt * blk_n < group_max:\n"
    )
    if control.count(old) != 1:
        raise ValueError("fused score guard did not match")
    out.mkdir(parents=True)
    for name, code in (("p60_long_decode_fast", control),
                       ("p61_group_max", control.replace(old, new))):
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
