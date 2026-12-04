"""Build P3-only Fixpipe tile experiments from the pinned p80 source."""

import argparse
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
BASE = PROJECT / "runs/p80-develop/sources/p80_live_qresident.py"
VARIANTS = {"n128_single": 128, "n256_single": 256}


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"p80 source changed around {old!r}")
    return source.replace(old, new, 1)


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    source = BASE.read_text(encoding="utf-8")
    start = source.index('@tilelang.jit(target="ascend")\ndef _resident_prefill(')
    end = source.index("\ndef _paired(", start)
    original = source[start:end]
    for name, width in VARIANTS.items():
        kernel = replace_once(original, "def _resident_prefill(", "def _resident_prefill_p85(")
        kernel = replace_once(kernel, "    tile = 128\n", f"    tile = {width}\n")
        for buffer in ("key_l0", "prod", "dots"):
            kernel = replace_once(kernel, f"{buffer}: 2,", f"{buffer}: 1,")

        wrapper_start = source.index("def _paired(", end)
        before = source[:wrapper_start]
        wrapper = source[wrapper_start:]
        wrapper = replace_once(
            wrapper,
            "    _resident_prefill(batch, rows, n, 512, NUM_BLOCKS)(",
            "    resident = _resident_prefill_p85 if (batch, rows, n) == (4, 2048, 2048) else _resident_prefill\n"
            "    resident(batch, rows, n, 512, NUM_BLOCKS)(",
        )
        candidate = before + kernel + wrapper
        compile(candidate, name, "exec")
        (out / f"{name}.py").write_text(candidate, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
