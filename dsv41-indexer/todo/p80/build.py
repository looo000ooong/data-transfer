"""Integrate the P79 prefill kernel for P2/P3 using live visibility lengths."""

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "runs/p79-develop/sources"
BASE = "p70_p2_n256_stage3"
CANDIDATE = "p80_live_qresident"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected source for {old!r}")
    return source.replace(old, new)


def max_length(indices):
    if len(indices) == 1:
        return f"Lengths[row + {indices[0]}]"
    half = len(indices) // 2
    return f"T.max({max_length(indices[:half])}, {max_length(indices[half:])})"


def build(out):
    base = (SOURCE_DIR / f"{BASE}.py").read_text(encoding="utf-8")
    resident = (SOURCE_DIR / "p79_bf16_qresident.py").read_text(encoding="utf-8")
    kernel = resident[resident.index("@T.macro"):resident.index("@tilelang.jit")]
    kernel = replace_once(kernel, "\n    local_row,\n", "\n")
    kernel = replace_once(kernel, "\n    ratio,\n", "\n")
    start = kernel.index("    masked =")
    end = kernel.index("\n\ndef prefill_kernel", start)
    kernel = kernel[:start] + '''    for q in T.Unroll(half, explicit=True):
        for j in T.Unroll(vectors, explicit=True):
            T.simd.vsts(packed[q, col + j * lane], accum[q, j], m32, "NORM_B32")
''' + kernel[end:]
    kernel = replace_once(kernel, "def prefill_kernel(batch, rows, keys, ratio, top, launch_blocks):",
                          "@tilelang.jit(target=\"ascend\")\ndef _resident_prefill(batch, rows, keys, top, launch_blocks):")
    kernel = replace_once(kernel, "    assert (top * ratio) % group == 0\n", "")
    kernel = replace_once(kernel, '        W: T.Tensor((batch * rows, 32), "float32"),\n',
                          '        W: T.Tensor((batch * rows, 32), "float32"),\n'
                          '        Lengths: T.Tensor((batch * rows,), "int32"),\n')
    kernel = replace_once(kernel, "                    first_local = local_row + sid * half\n", "")
    kernel = replace_once(kernel, "                    end = (local_row + group) // ratio",
                          f"                    end = T.min(keys, T.max(0, {max_length(range(8))}))")
    kernel = replace_once(kernel, "                                first_local,\n", "")
    kernel = replace_once(kernel, "                                ratio,\n", "")
    kernel = replace_once(kernel, "                        visible = (first_local + rnd + 1) // ratio\n",
                          "                        visible = T.min(keys, T.max(0, Lengths[row + sid * half + rnd]))\n")
    kernel = replace_once(kernel, "nk = T.uint16(nvec * 64 - top)",
                          'nk = tirx.reinterpret("uint16", T.int16(nvec * 64 - top))')
    kernel = replace_once(kernel, "                            # Map finite floats", '''                            if visible % 64 != 0:
                                with T.SimdVF():
                                    full = T.simd.pset(32)
                                    first = (nvec - 1) * 64
                                    ids = T.simd.vci(first, "int32")
                                    valid = T.simd.vcmps(ids, visible, full, "lt")
                                    x = T.simd.vld(packed[rnd, first], dist="NORM")
                                    ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                                    T.simd.vsts(packed[rnd, first], T.simd.vsel(x, ninf, valid), full, "NORM_B32")
                                T.ascend_pipe_barrier("PIPE_ALL")
                            # Map finite floats''')

    start = base.index("def _paired(")
    end = base.index("\n\ndef indexer_fwd_v41_topk_batched", start)
    wrapper = '''def _paired(q, k, weights, lengths):
    batch, rows, heads, dim = q.shape
    n = k.shape[1]
    vis = lengths.reshape(batch * rows).to(torch.int32).contiguous()
    output_shape = (batch, rows // 8, 2, 4, 512)
    indices = torch.empty(output_shape, device=q.device, dtype=torch.int32)
    values = torch.empty_like(indices, dtype=torch.float32)
    _resident_prefill(batch, rows, n, 512, NUM_BLOCKS)(
        q.reshape(-1, dim), k.reshape(-1, dim), weights.reshape(-1, heads), vis, indices, values)
    return indices.reshape(batch, rows, 512), values.reshape(batch, rows, 512)
'''
    candidate = base[:start] + kernel + wrapper + base[end:]
    compile(candidate, CANDIDATE, "exec")
    out.mkdir(parents=True, exist_ok=True)
    for name in (BASE, "p76_exact_radix", "p79_bf16_qresident"):
        (out / f"{name}.py").write_bytes((SOURCE_DIR / f"{name}.py").read_bytes())
    (out / f"{CANDIDATE}.py").write_text(candidate, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
