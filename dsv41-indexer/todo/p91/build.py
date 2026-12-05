"""Build the long decode candidate with the existing exact FP32 selector."""

import argparse
from pathlib import Path


HERE = Path(__file__).resolve().parent
NAME = "p91_long_sharded"


def build(out):
    p82 = (HERE.parent / "p82/p82_decode.py").read_text(encoding="utf-8")
    p83 = (HERE.parent / "p83/p83_decode.py").read_text(encoding="utf-8")
    selector = p82[p82.index("@T.macro\ndef select_f32"):p82.index("def p4_kernel(")]
    selector = selector.replace("packed, visible, oi, ov):", "packed, source_ids, visible, row, merged, oi, ov):")
    selector = selector.replace("    keys = 2048", "    keys = 4096")
    selector = selector.replace('                    x = T.simd.vld(packed[0, c * 64], dist="NORM")',
        '                    if merged:\n'
        '                        ids = T.simd.vld(source_ids[0, c * 64], "NORM_B32")\n'
        '                    else:\n'
        '                        ids = T.simd.vci(row * 4096 + c * 64, "int32")\n'
        '                    x = T.simd.vld(packed[0, c * 64], dist="NORM")')
    selector = selector.replace('                idxf = T.simd.vcvt(T.simd.vci(c * 64, "int32"), "float32")',
        '                if merged:\n'
        '                    selected_ids = T.simd.vld(source_ids[0, c * 64], "NORM_B32")\n'
        '                else:\n'
        '                    selected_ids = T.simd.vci(row * 4096 + c * 64, "int32")\n'
        '                idxf = T.simd.vcvt(selected_ids, "float32")')
    selector = selector.replace("oi[0, 0:512]", "oi[row, 0:512]").replace("ov[0, 0:512]", "ov[row, 0:512]")
    score = p83[p83.index("@T.macro\ndef score_f32"):p83.index("def p5_kernel(")]
    kernel = (HERE / "kernel.txt").read_text(encoding="utf-8")
    source = 'import tilelang\nimport tilelang.ascend.language as T\nfrom tvm import tirx\n\n\n' + selector + score + kernel
    compile(source, NAME, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{NAME}.py").write_text(source, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
