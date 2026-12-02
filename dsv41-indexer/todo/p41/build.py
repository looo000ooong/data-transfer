"""Generate the Q DMA and M-split experiment modules from p40 B_fix."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs/p40-develop/sources/B_fix.py"
sys.path.insert(0, str(ROOT / "todo/p38"))
from variants import integer_indices


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"expected {count} matches for {old!r}")
    return text.replace(old, new)


def q_flat(source):
    start = source.index("def _score_kernel_big(")
    stop = source.index("def _score_kernel_small(", start)
    big = source[start:stop]
    big = replace(big, 'q: T.Tensor((bsz * m, h, d)', 'q: T.Tensor((bsz * m * h, d)')
    big = replace(big, 'T.copy(q[b * m + im0, 0, 0], qb)', 'T.copy(q[(b * m + im0) * h, 0], qb)')
    source = source[:start] + big + source[stop:]
    score = source.index("_score_kernel_big(h, d, BLK_N_BIG")
    small = source.index("_score_kernel_small(h, d, BLK_N_SMALL", score)
    call = replace(source[score:small], "q.reshape(bsz * rows, h, d)", "q.reshape(bsz * rows * h, d)")
    return source[:score] + call + source[small:]


def m_split(source):
    start = source.index("def _fused_kernel(")
    end = source.index("_split_single =", start)
    body = source[start:end]
    body = replace(body, "half = blk_n // 2\n    nchunk = half // VL", "nchunk = blk_n // VL")
    body = replace(body, 'T.alloc_shared((qg * h, half), "float32")',
                   'T.alloc_shared((h, blk_n), "float32")', count=2)
    body = replace(body, 'T.alloc_shared((qg, half), "float32")',
                   'T.alloc_shared((1, blk_n), "float32")', count=2)
    body = replace(body, 'T.alloc_shared((qg, h), "float32")',
                   'T.alloc_shared((1, h), "float32")', count=2)
    for extra, buf in (("", "w_a"), (" + qg", "w_b")):
        begin = "im0" + extra
        body = replace(body, f"T.copy(w[{begin}, 0], {buf})",
                       f"T.dual_copy(w[{begin}:{begin} + qg, 0:h], {buf})")
    body = replace(body, "for qi in T.unroll(qg):", "for qi in T.unroll(1):", count=2)
    body = replace(body, "row = im0 + roff + qi\n"
                         "                                    T.dual_copy(ob[qi:qi + 1, 0:half],\n"
                         "                                                o[row:row + 1, kt * blk_n:kt * blk_n + blk_n])",
                         "row = im0 + roff\n"
                         "                                    T.dual_copy(ob, o[row:row + qg, kt * blk_n:kt * blk_n + blk_n])")
    return source[:start] + body + source[end:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source = BASE.read_text(encoding="utf-8")
    flat = q_flat(source)
    # Apply the known p38 change only to the standalone selector. The fused
    # selector has its own AIV layout and stays covered by the M-split candidate.
    split_start = flat.index("def _fused_kernel(")
    scatter = integer_indices(flat[:split_start]) + flat[split_start:]
    # Short rows that fit in K get their mask in the identity output VF.
    short_identity = replace(flat[:split_start], "                        if clv_ub[0] < n:",
                             "                        if clv_ub[0] < n and (n > 1024 or clv_ub[0] > k):")
    short_identity += flat[split_start:]
    variants = {
        "original": source,
        "q_flat": flat,
        "m_split_gm": m_split(flat),
        "scatter_indices": scatter,
        "short_identity": short_identity,
    }
    for name, text in variants.items():
        compile(text, name, "exec")
        (args.out / f"{name}.py").write_text(text, encoding="utf-8")
