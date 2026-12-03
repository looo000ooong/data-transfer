"""Keep the ordinary selector and dispatch signed or zero rows to p76."""

import argparse
from pathlib import Path
from textwrap import indent


TASK = Path(__file__).resolve().parent
SOURCES = TASK.parents[1] / "runs/p76-develop/sources"
BASE = "p70_p2_n256_stage3"
CANDIDATE = "p77_signed_fallback"
START = 'def _fused_kernel('
END = '_split_single ='
FALLBACK_START = '                                # Map finite floats to monotonically ordered unsigned keys'
SELECT_END = '                                # convert float indices to int32'
POSITIVE_START = '                                if n <= 32768:\n                                    with T.SimdVF():\n                                        mv = '
WEIGHT_GUARD = '''with T.SimdVF():
    full = T.simd.pset(32)
    active_heads = T.simd.vcmps(T.simd.vci(0, "int32"), T.int32(h), op="lt")
    weights_row = T.simd.vld(WEIGHT[0, 0], dist="NORM")
    min_weight = T.simd.vdupv(T.simd.vcmin(weights_row, active_heads), pos="POS_LOWEST")
    max_score = T.simd.vdupv(T.simd.vld(m_ub[0], dist="NORM"), pos="POS_LOWEST")
    one = T.simd.vdup(T.int32(1), "int32", full)
    zero = T.simd.vdup(T.int32(0), "int32", full)
    signed = T.simd.vsel(one, zero, T.simd.vcmps(min_weight, T.float32(0.0), op="lt"))
    guard = T.simd.vsel(one, signed, T.simd.vcmps(max_score, T.float32(0.0), op="le"))
    T.simd.vsts(exact_ub[0], guard, dist="ONEPT_B32", extent=1)
'''


def build(output):
    baseline_file = SOURCES / f"{BASE}.py"
    source = baseline_file.read_text(encoding="utf-8")
    exact = (SOURCES / "p76_exact_radix.py").read_text(encoding="utf-8")
    start = source.index(START)
    end = source.index(END, start)
    fused = source[start:end]
    ordinary = fused.index(POSITIVE_START)
    selected = fused.index(SELECT_END, ordinary)
    fallback = exact.index(FALLBACK_START, exact.index(START))
    fallback_end = exact.index(SELECT_END, fallback)
    step = " " * 32
    guard = (step + "if rnd == 0:\n" + indent(WEIGHT_GUARD.replace("WEIGHT", "w_a"), step + "    ")
             + step + "else:\n" + indent(WEIGHT_GUARD.replace("WEIGHT", "w_b"), step + "    ")
             + step + 'T.ascend_pipe_barrier("PIPE_ALL")\n')
    fused = (fused[:ordinary] + guard + step + "if exact_ub[0] != 0:\n"
             + indent(exact[fallback:fallback_end], "    ") + step + "else:\n"
             + indent(fused[ordinary:selected], "    ") + fused[selected:])
    anchor = '                    m_ub = T.alloc_shared((1,), "float32")'
    fused = fused.replace(anchor, anchor + '\n                    exact_ub = T.alloc_shared((1,), "int32")'
                          '\n                    key_ub = T.alloc_shared((n,), "uint32")', 1)
    candidate = source[:start] + fused + source[end:]
    compile(candidate, CANDIDATE, "exec")
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{BASE}.py").write_bytes(baseline_file.read_bytes())
    (output / f"{CANDIDATE}.py").write_text(candidate, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
