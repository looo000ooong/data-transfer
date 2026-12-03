"""Compare a smaller P3 tile with and without explicit L0 operand staging."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def replace_once(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f"unexpected match count for {old!r}")
    return code.replace(old, new)


def build(out):
    base = (ROOT / "runs/p68-develop/sources/p64_pair_wave_reverse.py").read_text(encoding="utf-8")
    tile256 = replace_once(
        base, "_fused_kernel(m, n, 512, cap=2048, rows_per_batch=rows)(",
        "blk_n = 256 if (batch, rows) == (4, 2048) else BLK_N\n"
        "    _fused_kernel(m, n, 512, blk_n=blk_n, cap=2048, rows_per_batch=rows)(",
    )
    start = tile256.index("def _fused_kernel(")
    end = tile256.index("\n    return main", start)
    explicit = tile256[start:end]
    explicit = replace_once(
        explicit, "                    for kt in T.Pipelined",
        "                    if blk_n == 256:\n"
        '                        k_l0b = T.alloc_l0b((blk_n, d), "bfloat16")\n'
        '                        q_l0a = T.alloc_l0a((qg * h, d), "bfloat16")\n'
        "                    for kt in T.Pipelined",
    )
    explicit = replace_once(
        explicit, "                            for acc, lg, ob, qb, wb, roff in (",
        "                            if blk_n == 256:\n"
        "                                T.copy(k_l1, k_l0b)\n"
        "                            for acc, lg, ob, qb, wb, roff in (",
    )
    explicit = replace_once(
        explicit, "                                T.gemm(qb, k_l1, acc, transpose_B=True, clear_accum=True)",
        "                                if blk_n == 256:\n"
        "                                    T.copy(qb, q_l0a)\n"
        "                                    T.gemm(q_l0a, k_l0b, acc, transpose_B=True, clear_accum=True)\n"
        "                                else:\n"
        "                                    T.gemm(qb, k_l1, acc, transpose_B=True, clear_accum=True)",
    )
    out.mkdir(parents=True)
    for name, code in (("p64_pair_wave_reverse", base), ("p69_n256", tile256),
                       ("p69_n256_l0", tile256[:start] + explicit + tile256[end:])):
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
