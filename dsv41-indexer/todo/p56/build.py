"""Freeze p50 and change only the P4 score tile from 256 to 128 columns."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    control = (ROOT / "runs/p54-develop/sources/p50_hist_register.py").read_text(encoding="utf-8")
    old = "        _score_kernel_small(h, d, BLK_N_SMALL, NUM_BLOCKS, 1, rows, bsz)(\n"
    new = (
        "        blk_n = 128 if (bsz, rows, n) == (1, 1, 2048) else BLK_N_SMALL\n"
        "        _score_kernel_small(h, d, blk_n, NUM_BLOCKS, 1, rows, bsz)(\n"
    )
    if control.count(old) != 1:
        raise ValueError("small score dispatch did not match")
    out.mkdir(parents=True)
    for name, code in (("p50_hist_register", control), ("p56_p4_n128", control.replace(old, new))):
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
