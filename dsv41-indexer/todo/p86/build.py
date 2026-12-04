"""Build the P3-only FP32 Fixpipe destination-pitch experiment."""

import argparse
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
BASE = PROJECT / "runs/p80-develop/sources/p80_live_qresident.py"
NAME = "n128_pitch144"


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
    kernel = replace_once(kernel, "def _resident_prefill(", "def _resident_prefill_p86(")
    kernel = replace_once(kernel, 'dots = T.alloc_shared((half * 32, tile), "float32")',
                          'dots = T.alloc_shared((half * 32, tile + 16), "float32")')
    kernel = replace_once(kernel, "T.dual_copy(prod, dots, unit_flag_ctrl=3)",
                          "T.dual_copy(prod, dots[0:half * 32, 0:tile], unit_flag_ctrl=3)")
    wrapper = replace_once(
        source[end:],
        "    _resident_prefill(batch, rows, n, 512, NUM_BLOCKS)(",
        "    resident = _resident_prefill_p86 if (batch, rows, n) == (4, 2048, 2048) else _resident_prefill\n"
        "    resident(batch, rows, n, 512, NUM_BLOCKS)(",
    )
    candidate = source[:end] + kernel + wrapper
    compile(candidate, NAME, "exec")
    (out / f"{NAME}.py").write_text(candidate, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
