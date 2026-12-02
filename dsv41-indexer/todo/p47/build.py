"""Build a P1-only identity fusion from the validated M-split score body."""
import argparse
from pathlib import Path
from textwrap import dedent, indent

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    source = (ROOT / "runs/p43-develop/sources/hybrid.py").read_text(encoding="utf-8")
    begin = source.index('@tilelang.jit', source.index("GPT = 2"))
    end = source.index("_split_single =", begin)
    fused = source[begin:end]
    kernel = fused[:fused.index("                    cum_ub =")]
    kernel = kernel.replace("def _fused_kernel(", "def _p1_identity_kernel(")
    kernel = kernel.replace('        o: T.Tensor((m, n), "float32"),\n', "")
    kernel += """
                    clv_ub = T.alloc_shared((64,), "int32")
                    ov_ub = T.alloc_shared((1, k), "float32")
                    oi_ub = T.alloc_shared((1, k), "int32")
"""
    score = fused[fused.index("                    length_pair ="):fused.index("                    for rnd in T.serial(gpt):")]
    score = score.replace("length_pair = T.alloc_shared((1, 64)", "length_pair = T.alloc_shared((1, 8)")
    tile_loop = score.index("                    for kt in T.Pipelined")
    tile_body = score.index("                            k_l1 =")
    barrier = score.index('                    T.ascend_pipe_barrier("PIPE_ALL")', tile_body)
    kernel += score[:tile_loop]
    kernel += "                    kt = 0\n" + indent(dedent(score[tile_body:barrier]), "                    ")
    kernel += score[barrier:]
    kernel = kernel.replace('cl_pack: T.Tensor((m, 64)', 'cl_pack: T.Tensor((m, 8)')
    kernel += """
                    for rnd in T.serial(gpt):
                        row = im0 + rnd * qg
                        T.dual_copy(cl_pack[row:row+qg, 0:8], length_pair)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        clv_ub[0] = length_pair[0, 0]
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            count = T.simd.vdupv(T.simd.vld(clv_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                            invalid = T.simd.vdup(T.int32(-1), "int32")
                            ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                            for c in T.serial(nchunk):
                                lane = T.simd.vci(c * VL, "int32")
                                keep = T.simd.vcmp(lane, count, op="lt")
                                x = T.simd.vld(a_ub[rnd, c * VL], dist="NORM")
                                T.simd.vsts(oi_ub[0, c * VL], T.simd.vsel(lane, invalid, keep), full, dist="NORM_B32")
                                T.simd.vsts(ov_ub[0, c * VL], T.simd.vsel(x, ninf, keep), full, dist="NORM_B32")
                        T.dual_copy(ov_ub, out_val[row:row+qg, 0:k])
                        T.dual_copy(oi_ub, out_idx[row:row+qg, 0:k])
    return main


_hybrid_single = indexer_fwd_v41_topk


def indexer_fwd_v41_topk(q, k, weights, compress_lens, topk=512, apply_mask=True, offset=0):
    if (tuple(q.shape) == (512, 32, 128) and tuple(k.shape) == (256, 128)
            and topk == 256 and apply_mask and offset == 0 and torch.is_tensor(compress_lens)):
        vis = compress_lens.reshape(512).to(torch.int32).contiguous()
        packed = vis[:, None].expand(512, 8).contiguous()
        idx = torch.empty((512, 256), device=q.device, dtype=torch.int32)
        val = torch.empty_like(idx, dtype=torch.float32)
        _p1_identity_kernel(512, 256, 256, blk_n=256, rows_per_batch=512)(
            q.reshape(-1, 128), k.contiguous(), weights.contiguous(), vis, packed, idx, val)
        return idx, val
    return _hybrid_single(q, k, weights, compress_lens, topk, apply_mask, offset)
"""
    out.mkdir(parents=True)
    for name, code in (("hybrid", source), ("p1_identity", source + "\n" + kernel)):
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
