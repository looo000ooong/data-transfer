"""Generate a P3-only benchmark kernel joining p78's Cube and p76's exact selector."""

import argparse
from pathlib import Path
from textwrap import dedent, indent


ROOT = Path(__file__).resolve().parents[2]
BASE = "p70_p2_n256_stage3"
EXACT = "p76_exact_radix"
CANDIDATE = "p79_bf16_qresident"


def build(out):
    source = (ROOT / "runs/p78-develop/sources/prefill_bf16.py").read_text(encoding="utf-8")
    exact_dir = ROOT / "runs/p76-develop/sources"
    exact = (exact_dir / f"{EXACT}.py").read_text(encoding="utf-8")
    entry = exact.index("def _fused_kernel(")
    start = exact.index("                                # Map finite floats", entry)
    end = exact.index("                                if not scan", start)
    rank_select = dedent(exact[start:end]).replace("nvec_ub[0]", "nvec")
    rank_select = rank_select.replace("T.int32(k)", "T.int32(top)").replace(" - k)", " - top)")
    rank_select = rank_select.replace("kpad // 64", "top // 64")

    macro, body = source.split("def prefill_kernel", 1)
    macro = macro.replace("from .selection import compact_topk_pair_simd, pack_ordered_keys", "from tvm import tirx\n\nimport tilelang")
    macro = macro.replace("    key_scale,\n", "").replace("    key_offset,\n", "")
    macro = macro.replace("    m16 = T.simd.pset(16)\n", "")
    macro = macro.replace('    scales = T.simd.alloc_local((vectors,), "float32")\n', "")
    macro = macro.replace('        scales[j] = T.simd.vld(key_scale[key_offset + j * lane], "NORM")\n', "")
    macro = macro[:macro.index("    neg_xor =")] + '''    masked = T.simd.vdup(-T.infinity("float32"), "float32", m32)
    for q in T.Unroll(half, explicit=True):
        limit = (local_row + q + 1) // ratio
        for j in T.Unroll(vectors, explicit=True):
            ids = T.simd.vci(col + j * lane, "int32")
            valid = T.simd.vcmps(ids, limit, m32, "lt")
            value = T.simd.vsel(accum[q, j], masked, valid)
            T.simd.vsts(packed[q, col + j * lane], value, m32, "NORM_B32")


'''
    body = body.replace("short_groups = min(groups_per_batch, (top * ratio) // group)", "short_groups = 0")
    body = body.replace('        QS: T.Tensor((batch * rows, 32), "float32"),\n', "")
    body = body.replace('        KS: T.Tensor((batch * keys,), "float32"),\n', "")
    body = body.replace('        O: T.Tensor((batch, groups_per_batch, 2, half, top), "int32"),',
                        '        OI: T.Tensor((batch, groups_per_batch, 2, half, top), "int32"),\n'
                        '        OV: T.Tensor((batch, groups_per_batch, 2, half, top), "float32"),')
    begin = body.index("            all_scales =")
    body = body[:begin] + body[body.index("            if total_active > 0:", begin):]
    begin = body.index("                    packed =")
    end = body.index("                    head_weight =", begin)
    body = body[:begin] + '                    packed = T.alloc_shared((half, keys), "float32")\n' + body[end:]
    begin = body.index("                    T.copy(QS[")
    end = body.index("                    n_parts =", begin)
    body = body[:begin] + '''                    T.copy(W[row + sid * half, 0], head_weight, l2_cache_ctrl=q_l2)
                    end = (local_row + group) // ratio
''' + body[end:]
    body = body.replace("                                all_scales,\n", "").replace("                                key_off,\n", "")
    body = body[:body.index("                    for pair_idx in")]
    selection = (Path(__file__).parent / "selection.txt").read_text(encoding="utf-8")
    selection = selection.replace("INSERT_EXACT_RANK", indent(rank_select.rstrip(), " " * 8))
    candidate = macro + "def prefill_kernel" + body + indent(selection, " " * 20) + "\n    return main\n"
    candidate += (Path(__file__).parent / "adapter.txt").read_text(encoding="utf-8")
    compile(candidate, CANDIDATE, "exec")
    out.mkdir(parents=True, exist_ok=True)
    for name in (BASE, EXACT):
        (out / f"{name}.py").write_bytes((exact_dir / f"{name}.py").read_bytes())
    (out / f"{CANDIDATE}.py").write_text(candidate, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
