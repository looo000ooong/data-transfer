"""Clear only the partial vector after candidate compaction."""
import argparse
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def tail_padding(source):
    source, init_count = re.subn(
        r'^(?P<i> +)zf = T.simd.vdup\(T.float32\(0.0\), "float32"\)\n'
        r'(?P=i)for zc in T.serial\(cap // 64\):\n'
        r'(?P=i)    T.simd.vsts\(cv_ub\[zc \* 64\], zf, dist="NORM_B32"\)\n',
        "", source, flags=re.MULTILINE,
    )
    tail = (
        'tail = cnt_ub[0] % 64',
        'if tail != 0:',
        '    with T.SimdVF():',
        '        lanes = T.simd.vci(0, "int32")',
        '        count = T.simd.vdup(tail, "int32")',
        '        missing = T.simd.vcmp(lanes, count, op="ge")',
        '        zf = T.simd.vdup(T.float32(0.0), "float32")',
        '        T.simd.vsts(cv_ub[cnt_ub[0] // 64 * 64], zf, missing, dist="NORM_B32")',
        'T.ascend_pipe_barrier("PIPE_ALL")',
    )

    def insert_tail(match):
        return match[0] + "".join(match["i"] + line + "\n" for line in tail)

    source, tail_count = re.subn(
        r'^(?P<i> +)cnt_ub\[0\] = run_ub\[0\]\n',
        insert_tail, source, flags=re.MULTILINE,
    )
    if init_count != 2 or tail_count != 2:
        raise ValueError("expected the standalone and fused compaction paths")
    return source


def main(out):
    control = (ROOT / "runs/p51-develop/sources/p50_hist_register.py").read_text(encoding="utf-8")
    out.mkdir(parents=True)
    for name, code in (
        ("p50_hist_register", control),
        ("p52_compact_tail", tail_padding(control)),
    ):
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
