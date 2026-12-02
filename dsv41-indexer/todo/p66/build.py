"""Change the order of independent GEMM and Fixpipe operations in the fused score."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    control = (ROOT / "runs/p64-develop/sources/p64_pair_wave_reverse.py").read_text(encoding="utf-8")
    start = control.index("def _fused_kernel(")
    end = control.index("\n    return main", start)
    fused = control[start:end]
    old = (
        "                            for acc, lg, ob, qb, wb, roff in (\n"
        "                                (acc0, lg0, ob0, q_l1a, w_a, 0),\n"
        "                                (acc1, lg1, ob1, q_l1b, w_b, qg),\n"
        "                            ):\n"
        "                                T.gemm(qb, k_l1, acc, transpose_B=True, clear_accum=True)\n"
        "                                T.dual_copy(acc, lg)\n"
    )
    gemms = (
        "                            T.gemm(q_l1a, k_l1, acc0, transpose_B=True, clear_accum=True)\n"
        "                            T.gemm(q_l1b, k_l1, acc1, transpose_B=True, clear_accum=True)\n"
    )
    if fused.count(old) != 1:
        raise ValueError("could not identify the independent score groups")
    for name, replacement in (
        ("p66_gemm_pair_early", gemms
         + "                            for acc, lg, wb, roff in ((acc0, lg0, w_a, 0), (acc1, lg1, w_b, qg)):\n"
         + "                                T.dual_copy(acc, lg)\n"),
        ("p66_fixpipe_pair_early", gemms
         + "                            T.dual_copy(acc0, lg0)\n"
         + "                            T.dual_copy(acc1, lg1)\n"
         + "                            for lg, wb, roff in ((lg0, w_a, 0), (lg1, w_b, qg)):\n"),
    ):
        code = control[:start] + fused.replace(old, replacement) + control[end:]
        compile(code, name, "exec")
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")
    (out / "p64_pair_wave_reverse.py").write_text(control, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
