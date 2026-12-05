"""Build p91 and p92 with identical fused glue and a standalone 4K selector."""

import argparse
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "runs/p91-develop/sources/p91_long_sharded.py"
NAME = "p92_long_radix8"

SELECTOR_ENTRY = '''

def selector_kernel():
    @T.prim_func
    def main(
        scores: T.Tensor((1, 4096), "float32"),
        lengths: T.Tensor((1,), "int32"),
        oi: T.Tensor((1, 512), "int32"),
        ov: T.Tensor((1, 512), "float32"),
    ):
        with T.Kernel(1) as block:
            packed = T.alloc_shared((1, 4096), "float32")
            T.copy(scores, packed)
            T.ascend_pipe_barrier("PIPE_ALL")
            select_f32(packed, packed, lengths[0], block, False, oi, ov)

    return main
'''


def build(out):
    source = BASE.read_text(encoding="utf-8")
    start = source.index("        # For each digit, map lesser prefixes")
    end = source.index("        # pass B:", start)
    radix = (HERE / "radix.txt").read_text(encoding="utf-8")
    candidate = source[:start] + radix + source[end:]
    candidate = candidate.replace("ngt_ub =", "need_ub =", 1)
    old = ('            ngtv = T.simd.vdupv(T.simd.vld(ngt_ub[0], dist="NORM_B32"), pos="POS_LOWEST")\n'
           '            needv = T.simd.vsub(T.simd.vdup(T.int32(top), "int32"), ngtv)')
    if candidate.count(old) != 1:
        raise ValueError("Unexpected p91 selector source")
    candidate = candidate.replace(old, '            needv = T.simd.vdupv(T.simd.vld(need_ub[0], dist="NORM_B32"), pos="POS_LOWEST")')
    out.mkdir(parents=True, exist_ok=True)
    for name, code in (("p91_long_sharded", source), (NAME, candidate)):
        code += SELECTOR_ENTRY
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
