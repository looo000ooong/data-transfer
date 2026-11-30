"""Diagnostic C2: hoist q/w out of the n-tile loop (q reused per m row)."""
import torch, tilelang
import tilelang.ascend.language as T

H, D, BLK_N, NUM_BLOCKS = 32, 128, 128, 32

@tilelang.jit(target="ascend")
def score_c2(h=H, d=D, blk_n=BLK_N, num_blocks=NUM_BLOCKS):
    m = T.symbolic("m"); n = T.symbolic("n")
    @T.prim_func
    def main(q: T.Tensor((m, h, d), "bfloat16"),
             k: T.Tensor((n, d), "bfloat16"),
             w: T.Tensor((m, h), "float32"),
             o: T.Tensor((m * n,), "float32")):
        nt = n // blk_n
        with T.Kernel(num_blocks) as bx:
            for im in T.Persistent([m], num_blocks, bx):
                q_l1 = T.alloc_l1((h, d), "bfloat16")
                k_l1 = T.alloc_l1((blk_n, d), "bfloat16")
                acc = T.alloc_l0c((blk_n, h), "float32")
                logits_ub = T.alloc_shared((blk_n // 2, h), "float32")
                w_ub = T.alloc_shared((h,), "float32")
                out_ub = T.alloc_shared((blk_n // 2,), "float32")
                T.copy(q[im, 0, 0], q_l1)
                T.copy(w[im, 0], w_ub)
                for i1n in T.serial(nt):
                    T.copy(k[i1n * blk_n, 0], k_l1)
                    T.gemm(k_l1, q_l1, acc, transpose_B=True, clear_accum=True)
                    T.dual_copy(acc, logits_ub)
                    with T.SimtVF(threads=blk_n // 2):
                        for i in T.Parallel(blk_n // 2):
                            out_ub[i] = 0.0
                            for j in T.serial(h):
                                out_ub[i] += T.max(logits_ub[i, j], 0) * w_ub[j]
                    base = im * n + i1n * blk_n
                    T.dual_copy(out_ub, o[base : base + blk_n])
    return main

def indexer_c2(q, k, w):
    m, h, d = q.shape; n = k.shape[0]
    o = torch.empty((m, n), device=q.device, dtype=torch.float32)
    score_c2(h, d, BLK_N, NUM_BLOCKS)(q.contiguous(), k.contiguous(), w.contiguous(), o.reshape(-1))
    return o
