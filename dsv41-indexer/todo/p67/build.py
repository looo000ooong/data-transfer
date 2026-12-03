"""Build independent P3 AIC and AIV MTE2 prefetch probes."""
import argparse
from pathlib import Path
from textwrap import indent

ROOT = Path(__file__).resolve().parents[2]


def replace_once(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f"unexpected match count for {old!r}")
    return code.replace(old, new)


def cube_offset(code):
    begin = code.index("                    for kt in T.Pipelined(nt, num_stages=2):")
    end = code.index('                    T.ascend_pipe_barrier("PIPE_ALL")', begin)
    parts = code[begin:end].splitlines(keepends=True)
    loop, guard = parts[:2]
    slot = "k_l1[kt % 2, 0:blk_n, 0:d]"
    load = (
        "                                key_start = (im0 // rows_per_batch) * n + kt * blk_n\n"
        f"                                T.copy(kk[key_start:key_start+blk_n, 0:d], {slot})\n"
    )
    staged = (
        '                    k_l1 = T.alloc_l1((2, blk_n, d), "bfloat16")\n'
        + loop.replace("num_stages=2", 'num_stages=2, annotations={"enable_offset": True}')
        + "                        with T.Stage(0):\n"
        + indent(guard + load, "    ")
        + "                        with T.Stage(1):\n"
        + indent(guard + "".join(parts[4:]).replace("T.gemm(qb, k_l1,", f"T.gemm(qb, {slot},"), "    ")
    )
    return code[:begin] + staged + code[end:]


def vector_lengths(code):
    code = replace_once(
        code, 'length_pair = T.alloc_shared((1, 64), "int32")',
        'length_a = T.alloc_shared((1, 64), "int32")\n'
        '                    length_b = T.alloc_shared((1, 64), "int32")',
    )
    code = replace_once(
        code, "                    for kt in T.Pipelined",
        "                    T.dual_copy(cl_pack[im0:im0+qg, 0:64], length_a)\n"
        "                    T.dual_copy(cl_pack[im0+qg:im0+2*qg, 0:64], length_b)\n"
        "                    for kt in T.Pipelined",
    )
    return replace_once(
        code,
        '                    for rnd in T.serial(gpt):\n'
        '                        row = im0 + rnd*qg\n'
        '                        T.dual_copy(cl_pack[row:row+2, 0:64], length_pair)\n',
        '                    for rnd, length_pair in ((0, length_a), (1, length_b)):\n'
        '                        row = im0 + rnd*qg\n',
    )


def build(out):
    source = (ROOT / "runs/p64-develop/sources/p64_pair_wave_reverse.py").read_text(encoding="utf-8")
    begin = source.index("def _fused_kernel(")
    end = source.index("\n    return main", begin)
    fused = source[begin:end]
    variants = {"p64_pair_wave_reverse": source}
    for name, transform in (("p67_k_offset", cube_offset), ("p67_lengths_prefetch", vector_lengths)):
        variants[name] = source[:begin] + transform(fused) + source[end:]
    out.mkdir(parents=True)
    for name, code in variants.items():
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
