"""Build separate P3 tile-width, P3 staging-depth and P2 transfer candidates."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTROL = "p69_n256"


def replace_once(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f"unexpected match count for {old!r}")
    return code.replace(old, new)


def build(out):
    base = (ROOT / f"runs/p69-develop/sources/{CONTROL}.py").read_text(encoding="utf-8")
    width = "    blk_n = 256 if (batch, rows) == (4, 2048) else BLK_N"
    prefetch = replace_once(
        base,
        "for kt in T.Pipelined(nt, num_stages=2):",
        "for kt in T.Pipelined(nt, num_stages=3 if m == 8192 and rows_per_batch == 2048 else 2):",
    )
    variants = {
        CONTROL: base,
        "p70_p3_n128": replace_once(base, width, width.replace("256", "128")),
        "p70_p3_stage3": prefetch,
        "p70_p2_n256": replace_once(base, width, "    blk_n = 256"),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, source in variants.items():
        compile(source, name, "exec")
        (out / f"{name}.py").write_text(source, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
