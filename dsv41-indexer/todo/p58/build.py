"""Generate a shape-specific decode dispatch through the public entry points."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    control = (ROOT / "runs/p56-develop/sources/p50_hist_register.py").read_text(encoding="utf-8")
    candidate = control + (Path(__file__).with_name("fast_dispatch.inc")).read_text(encoding="utf-8")
    out.mkdir(parents=True)
    for name, source in (("p50_hist_register", control), ("p58_decode_fast", candidate)):
        compile(source, name, "exec")
        (out / f"{name}.py").write_text(source, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
