"""Use PR33-style packed prefixes and exact FP32 refinement in long decode."""

import argparse
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
P92 = PROJECT / "runs/p92-develop/sources/p92_long_radix8.py"
P90 = PROJECT / "runs/p90-develop/sources/p90_radix7.py"
NAME = "p96_pr33_exact"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected source around {old!r}")
    return source.replace(old, new, 1)


def build(out):
    source = P92.read_text(encoding="utf-8")
    p90 = P90.read_text(encoding="utf-8")
    start = p90.index("@T.macro\ndef bucket_radix(")
    end = p90.index('@tilelang.jit(target="ascend")\ndef _resident_prefill_p90(', start)
    macros = p90[start:end]
    macros = replace_once(macros, "capacity, cutoff, need):", "capacity, cutoff, need, packed_bytes, hist_len):")
    macros = replace_once(macros,
        "        bucket_radix(keys_ub, nvec, nvec * 64, rank, T.uint32(0), 0, coarse, need)",
        "        coarse_pr33(packed_bytes, hist_len, 512, coarse)")
    macros = replace_once(macros, "high = T.simd.vshrs(key, 18)", "high = T.simd.vshrs(key, 16)")
    # The first refinement digit compares two prefix bits already fixed by compaction.
    macros = replace_once(macros, "coarse[0], 3, exact, need)", "coarse[0] >> 2, 3, exact, need)")

    source = replace_once(source, '        key_ub = T.alloc_shared((keys,), "uint32")',
        '        key_ub = T.alloc_shared((keys,), "uint32")\n'
        '        high16 = T.alloc_shared((keys,), "uint16")\n'
        '        packed_bytes = T.view(high16, shape=(keys * 2,), dtype="uint8")\n'
        '        hist_len = T.ceildiv(visible, 256) * 256')
    source = replace_once(source, '                T.simd.vsts(key_ub[c * 64], key, full, dist="NORM_B32")',
        '''                T.simd.vsts(key_ub[c * 64], key, full, dist="NORM_B32")
                prefix = tirx.reinterpret("uint16x128", T.simd.vshrs(key, 16))
                T.simd.vsts(high16[c * 64], prefix, full, "PK_B32", extent=64)
            m16 = T.simd.pset(16)
            zero16 = T.simd.vdup(T.uint16(0), "uint16", m16)
            for c in T.serial(nvec, hist_len // 64):
                T.simd.vsts(high16[c * 64], zero16, full, "PK_B32", extent=64)''')
    start = source.index("        # Out-of-prefix keys clamp")
    end = source.index("        # pass B:", start)
    source = source[:start] + (
        '        cutoff_bucket_f32(key_ub, nvec, nvec * 64 - top, keys, lo_ub, need_ub, packed_bytes, hist_len)\n'
        '        T.ascend_pipe_barrier("PIPE_ALL")\n'
        '        cp = nvec * 64\n') + source[end:]
    prefix = (HERE / "prefix.txt").read_text(encoding="utf-8")
    source = replace_once(source, "@T.macro\ndef select_f32(", prefix + "\n" + macros + "@T.macro\ndef select_f32(")
    compile(source, NAME, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{NAME}.py").write_text(source, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
