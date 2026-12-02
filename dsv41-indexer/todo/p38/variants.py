"""Materialize independent experiments from the pinned p37 source."""

import argparse
import ast
from pathlib import Path
import subprocess
import textwrap


PROJECT = Path(__file__).resolve().parents[2]
PIN = "487001e00761c233f279001f635d9f241df27eda"


def replace(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError(f"expected {count} source matches for {old!r}")
    return source.replace(old, new)


def score_epilogue(source, mode):
    start = source.index("def _score_kernel_big(")
    end = source.index('@tilelang.jit(target="ascend")', start)
    body = source[start:end]
    if mode == "unroll":
        body = replace(body, "for j in T.serial(h):", "for j in T.unroll(h):", count=2)
    else:
        for weights, indent in (("wb", 44), ("w_a", 40)):
            space = " " * indent
            old = ("accv[c] = T.simd.vadd(\n" + space + "    accv[c],\n" + space
                   + f"    T.simd.vmuls(T.simd.vrelu(xr, full), {weights}[qi, j], full),\n"
                   + space + "    full,\n" + space + ")")
            body = replace(body, old, f"T.simd.vaxpy(accv[c], T.simd.vrelu(xr, full), {weights}[qi, j], full)")
    return source[:start] + body + source[end:]


def tight_cap(source):
    # No row can contribute more than n candidates in the 2048-wide scan.
    return replace(source, "    _topk_kernel(m, n, kk, 56, CAP, NL, kpad, 1 if scan else 0)",
                   "    cap = min(CAP, n) if scan and n == 2048 else CAP\n"
                   "    _topk_kernel(m, n, kk, 56, cap, NL, kpad, 1 if scan else 0)")


def vector_max(source):
    # Accumulate lane-wise maxima and perform one horizontal reduction per row.
    return replace(source,
                   "                                            macc = T.simd.vmax(macc, T.simd.vcmax(x))\n"
                   '                                    T.simd.vsts(m_ub[0], macc, dist="ONEPT_B32", extent=1)',
                   "                                            macc = T.simd.vmax(macc, x)\n"
                   '                                    T.simd.vsts(m_ub[0], T.simd.vcmax(macc), dist="ONEPT_B32", extent=1)')


def narrow_copy(source):
    return replace(source, "                        T.copy(logits[row, 0:n], a_ub)",
                   "                        if scan and n == 2048:\n"
                   "                            if nvec_ub[0] > 0:\n"
                   "                                width = nvec_ub[0] * 64\n"
                   "                                T.copy(logits[row, 0:width], a_ub[0:width])\n"
                   "                        else:\n"
                   "                            T.copy(logits[row, 0:n], a_ub)")


def copy_mask_boundary(source):
    # Mask only a partial vector. A cl aligned to 64 never scans the next vector.
    return replace(source, "                        if clv_ub[0] < n:\n",
                   "                        if (clv_ub[0] < n) and ((not scan) or (clv_ub[0] % 64 != 0)):\n")


def skip_valid_fill(source):
    # With scan and a resident row, cl<=k has already taken the identity path.
    start = source.index("                            # slots past the row's visible length")
    end = source.index("                            T.copy(ov_ub[0:k]", start)
    return (source[:start] + "                            if not scan or n > 32768:\n"
            + textwrap.indent(source[start:end], "    ") + source[end:])


def integer_indices(source):
    source = replace(source, 'cif_ub = T.alloc_shared((cap,), "float32")',
                     'cif_ub = T.alloc_shared((cap,), "int32")')
    source = replace(source, '            oif_ub = T.alloc_shared((kpad,), "float32")\n', '')
    source = replace(source, 'idxf = T.simd.vcvt(idx, "float32")\n                                        T.simd.vscatter(idxf,',
                     'T.simd.vscatter(idx,')
    source = replace(source, 'T.simd.vscatter(idxf, oif_ub[0]', 'T.simd.vscatter(idxf, oi_ub[0]')
    start = source.index("                            # convert float indices to int32")
    tail = source.index("                            # slots past", start)
    guard = source.find("                            if not scan or n > 32768:", start, tail)
    end = guard if guard >= 0 else tail
    return source[:start] + source[end:]


def signed_torch(source):
    # Independent exact control for finite signed logits. Keep the public API
    # so the contract probe can exercise score, masking and top-k together.
    start = source.index("def topk_tl(")
    end = source.index("def indexer_fwd_v41_topk(", start)
    return source[:start] + '''def topk_tl(logits, k, cl=None, scan=False):
    m, n = logits.shape
    k = min(k, n)
    if cl is None:
        cl = torch.full((m,), n, device=logits.device, dtype=torch.int32)
    cl = cl.reshape(-1)
    columns = torch.arange(n, device=logits.device, dtype=torch.int32)
    masked = logits.masked_fill(columns[None, :] >= cl[:, None], float("-inf"))
    indices = masked.topk(k, dim=-1, sorted=False).indices
    indices = indices.sort(dim=-1).values
    valid = indices < cl[:, None]
    values = masked.gather(1, indices)
    return indices.to(torch.int32).masked_fill(~valid, -1), values.masked_fill(~valid, float("-inf"))


''' + source[end:]


def signed_tilelang(source):
    source = replace(source, "def topk_tl(logits,", "def _original_topk(logits,")
    insert = source.index("def indexer_fwd_v41_topk(")
    kernel = Path(__file__).with_name("signed_select.inc").read_text(encoding="utf-8")
    return source[:insert] + kernel + "\n\n" + source[insert:]


VARIANTS = {
    "score_fma": ("score", lambda src: score_epilogue(src, "fma")),
    "score_unroll": ("score", lambda src: score_epilogue(src, "unroll")),
    "topk_cap": ("topk", tight_cap),
    "topk_max": ("topk", vector_max),
    "topk_fill": ("topk", skip_valid_fill),
    "topk_indices": ("topk", integer_indices),
    "topk_copy": ("topk", lambda src: copy_mask_boundary(narrow_copy(src))),
    "topk_combined": ("topk", lambda src: copy_mask_boundary(narrow_copy(vector_max(tight_cap(src))))),
    "mixed": ("score", lambda src: skip_valid_fill(vector_max(tight_cap(score_epilogue(src, "fma"))))),
    "signed_torch": ("contract", signed_torch),
    "signed_tilelang": ("contract", signed_tilelang),
}


def materialize(output):
    source = subprocess.check_output(
        ["git", "show", f"{PIN}:dsv41-indexer/delivery/indexer_fwd_v41.py"],
        cwd=PROJECT, encoding="utf-8",
    )
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, transform in [("p37", lambda src: src), *(
        (name, transform) for name, (_, transform) in VARIANTS.items()
    )]:
        modified = transform(source)
        ast.parse(modified, filename=f"{name}.py")
        path = output / f"{name}.py"
        path.write_text(modified, encoding="utf-8")
        paths[name] = path
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for path in materialize(args.output).values():
        print(path)
