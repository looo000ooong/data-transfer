"""Generate two head-accumulation variants for the fused P2/P3 epilogue."""
import argparse
from pathlib import Path
import re
from textwrap import dedent, indent

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    control = (ROOT / "runs/p52-develop/sources/p50_hist_register.py").read_text(encoding="utf-8")
    start = control.index("def _fused_kernel(")
    end = control.index("\n    return main", start)
    section = control[start:end]
    # The enclosing barrier is outside the VF, so use the output store as
    # the end of the replacement span.
    match = re.search(
        r'^(?P<i> +)accv = T.simd.alloc_local\(\(nchunk,\), "float32"\)\n'
        r'.*?T.simd.vsts\(a_ub\[roff // qg, kt \* blk_n \+ c \* VL\], accv\[c\], full\)\n',
        section, re.MULTILINE | re.DOTALL,
    )
    if match is None:
        raise ValueError("fused head reduction not found")
    old = dedent(match[0])
    begin = old.index("for j in T.serial(h):\n")
    finish = old.index("\nfor c in T.unroll(nchunk):", begin)
    loop_header = "for j in T.serial(h):\n"
    body = old[begin + len(loop_header):finish]
    tile4 = (old[:begin] + "for jg in T.serial(h // 4):\n"
             + "    for jlane in T.unroll(4):\n"
             + "        j = jg * 4 + jlane\n" + indent(body, "    ") + old[finish:])
    split2 = dedent('''\
    accum0 = T.simd.alloc_local((nchunk,), "float32")
    accum1 = T.simd.alloc_local((nchunk,), "float32")
    for c in T.unroll(nchunk):
        accum0[c] = T.simd.vdup(0.0, "float32", full)
        accum1[c] = T.simd.vdup(0.0, "float32", full)
    for j in T.serial(h // 2):
        for c in T.unroll(nchunk):
            x0 = T.simd.vld(lg[qi * h + j, c * VL])
            x1 = T.simd.vld(lg[qi * h + j + h // 2, c * VL])
            accum0[c] = T.simd.vadd(accum0[c], T.simd.vmuls(T.simd.vrelu(x0, full), wb[qi, j], full), full)
            accum1[c] = T.simd.vadd(accum1[c], T.simd.vmuls(T.simd.vrelu(x1, full), wb[qi, j + h // 2], full), full)
    for c in T.unroll(nchunk):
        accv = T.simd.vadd(accum0[c], accum1[c], full)
        T.simd.vsts(a_ub[roff // qg, kt * blk_n + c * VL], accv, full)
    ''')
    variants = {"p50_hist_register": control}
    for name, replacement in (("p54_epilogue_unroll4", tile4), ("p54_epilogue_two_chains", split2)):
        code = section[:match.start()] + indent(replacement, match["i"]) + section[match.end():]
        variants[name] = control[:start] + code + control[end:]
    out.mkdir(parents=True)
    for name, code in variants.items():
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
