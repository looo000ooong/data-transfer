"""Build the P3-only last-bin tie-quota experiment from p87."""

import argparse
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
BASE = PROJECT / "runs/p80-develop/sources/p80_live_qresident.py"
P87 = PROJECT / "runs/p87-develop/sources/p87_bucket32.py"
NAME = "p88_hist_quota"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"p87 source changed around {old!r}")
    return source.replace(old, new, 1)


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    source = P87.read_text(encoding="utf-8")
    source = source.replace("_resident_prefill_p87", "_resident_prefill_p88")
    source = replace_once(source, "digit_start, result):", "digit_start, result, need):")
    source = replace_once(source, "\n        prefix = T.simd.vadd(lower, T.simd.vsub(index, one32))\n",
        """
        prefix = T.simd.vadd(lower, T.simd.vsub(index, one32))
        if digit_start != 0 and digit == 2:
            above = T.simd.vcmps(cum, nk, op="gt")
            big16 = T.simd.vdup(T.int16(32767), "int16", m16)
            selected = T.simd.vsel(tirx.reinterpret("int16x128", cum), big16, above)
            le = T.simd.vdupv(T.simd.vcmin(selected), pos="POS_LOWEST")
            # Inclusive end of the cutoff bin minus the zero-based padded rank.
            le32 = T.simd.vcvt(T.simd.vcvt(le, "float32"), "int32")
            quota = T.simd.vsub(le32, T.simd.vdup(rank, "int32", full))
            T.simd.vsts(need[0], quota, dist="ONEPT_B32", extent=1)
""")
    source = replace_once(source, "rank, capacity, cutoff):", "rank, capacity, cutoff, need):")
    source = replace_once(source, "T.uint32(0), 0, coarse)", "T.uint32(0), 0, coarse, need)")
    source = replace_once(source, "coarse[0], 3, exact)", "coarse[0], 3, exact, need)")

    start = source.index("                            cutoff_bucket_f32(key_ub,")
    end = source.index("                            # pass B:", start)
    source = source[:start] + '''                            cutoff_bucket_f32(key_ub, nvec, nvec * 64 - top, keys, lo_ub, ngt_ub)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            cp = nvec * 64
''' + source[end:]
    old = '''                                ngtv = T.simd.vdupv(T.simd.vld(ngt_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                                needv = T.simd.vsub(T.simd.vdup(T.int32(top), "int32"), ngtv)
'''
    new = '''                                needv = T.simd.vdupv(T.simd.vld(need_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
'''
    start = source.index("def _resident_prefill_p88(")
    prefix, candidate = source[:start], source[start:]
    candidate = replace_once(candidate, old, new)
    source = prefix + candidate.replace("ngt_ub", "need_ub")
    compile(source, NAME, "exec")
    (out / f"{NAME}.py").write_text(source, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
