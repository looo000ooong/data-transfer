"""Build the P3-only exact FP32 threshold-bucket selector."""

import argparse
from pathlib import Path
import textwrap


PROJECT = Path(__file__).resolve().parents[2]
BASE = PROJECT / "runs/p80-develop/sources/p80_live_qresident.py"
NAME = "p87_bucket32"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"p80 source changed around {old!r}")
    return source.replace(old, new, 1)


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    source = BASE.read_text(encoding="utf-8")
    start = source.index('@tilelang.jit(target="ascend")\ndef _resident_prefill(')
    end = source.index("\ndef _paired(", start)
    kernel = source[start:end]
    kernel = replace_once(kernel, "def _resident_prefill(", "def _resident_prefill_p87(")
    first = kernel.index("                            # For each digit, map lesser prefixes")
    last = kernel.index("                            cp = nvec * 64", first)
    replacement = '''cutoff_bucket_f32(key_ub, nvec, nvec * 64 - top, keys, lo_ub)
T.ascend_pipe_barrier("PIPE_ALL")
'''
    kernel = kernel[:first] + textwrap.indent(replacement, " " * 28) + kernel[last:]
    wrapper = replace_once(
        source[end:],
        "    _resident_prefill(batch, rows, n, 512, NUM_BLOCKS)(",
        "    resident = _resident_prefill_p87 if (batch, rows, n) == (4, 2048, 2048) else _resident_prefill\n"
        "    resident(batch, rows, n, 512, NUM_BLOCKS)(",
    )
    selector = Path(__file__).with_name("selector.txt").read_text(encoding="utf-8")
    candidate = source[:end] + "\n\n" + selector + "\n\n" + kernel + wrapper
    compile(candidate, NAME, "exec")
    (out / f"{NAME}.py").write_text(candidate, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
