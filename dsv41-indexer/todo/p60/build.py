"""Generate a long-decode specialization without changing the devices' kernels."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    control = (ROOT / "runs/p59-develop/sources/p59_prepared.py").read_text(encoding="utf-8")
    candidate = control + Path(__file__).with_name("long_decode.inc").read_text(encoding="utf-8")
    out.mkdir(parents=True)
    for name, code in (("p59_prepared", control), ("p60_long_decode_fast", candidate)):
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
