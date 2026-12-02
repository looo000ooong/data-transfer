"""Add an explicit reusable decode binding to the verified p58 public entry."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    source = (ROOT / "runs/p58-develop/sources/p58_decode_fast.py").read_text(encoding="utf-8")
    candidate = source + Path(__file__).with_name("prepared.inc").read_text(encoding="utf-8")
    out.mkdir(parents=True)
    for name, code in (("p58_decode_fast", source), ("p59_prepared", candidate)):
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
