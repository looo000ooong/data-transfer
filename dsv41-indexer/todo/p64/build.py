"""Try a round-trip assignment of P3 persistent score/selection pairs."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    base = (ROOT / "runs/p63-develop/sources/p60_long_decode_fast.py").read_text(encoding="utf-8")
    start = base.index("def _fused_kernel(")
    end = base.index("\n    return main", start)
    fused = base[start:end]
    old = "            for pair in T.Persistent([nrt // 2], num_blocks, bx):\n"
    new = (
        "            for pair_id in T.Persistent([nrt // 2], num_blocks, bx):\n"
        "                if m == 8192 and rows_per_batch == 2048:\n"
        "                    wave = pair_id // num_blocks\n"
        "                    first = wave * num_blocks\n"
        "                    width = T.min(num_blocks, nrt // 2 - first)\n"
        '                    pair = T.alloc_var("int32")\n'
        "                    pair = T.if_then_else(wave % 2 == 0, pair_id,\n"
        "                                          first * 2 + width - 1 - pair_id)\n"
        "                else:\n"
        "                    pair = pair_id\n"
    )
    if fused.count(old) != 1:
        raise ValueError("persistent pair loop did not match")
    candidate = base[:start] + fused.replace(old, new) + base[end:]
    out.mkdir(parents=True)
    for name, code in (("p60_long_decode_fast", base), ("p64_pair_wave_reverse", candidate)):
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
