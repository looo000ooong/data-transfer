"""Use the p90 threshold bucket for the final merge of the p92 kernel."""

import argparse
from pathlib import Path
from textwrap import indent


PROJECT = Path(__file__).resolve().parents[2]
P92 = PROJECT / "runs/p92-develop/sources/p92_long_radix8.py"
P90 = PROJECT / "runs/p90-develop/sources/p90_radix7.py"
NAME = "p95_merge_bucket"


def build(out):
    source = P92.read_text(encoding="utf-8")
    p90 = P90.read_text(encoding="utf-8")
    start = p90.index("@T.macro\ndef bucket_radix(")
    end = p90.index('@tilelang.jit(target="ascend")\ndef _resident_prefill_p90(', start)
    macros = p90[start:end]

    start = source.index("        # Out-of-prefix keys clamp")
    end = source.index("        T.ascend_pipe_barrier", start)
    local_radix = source[start:end]
    merge = ("        if merged:\n"
             "            cutoff_bucket_f32(key_ub, nvec, nvec * 64 - top, keys, lo_ub, need_ub)\n"
             "        else:\n")
    candidate = source[:start] + merge + indent(local_radix, "    ") + source[end:]
    candidate = candidate.replace("@T.macro\ndef select_f32(", macros + "@T.macro\ndef select_f32(", 1)
    compile(candidate, NAME, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{NAME}.py").write_text(candidate, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
