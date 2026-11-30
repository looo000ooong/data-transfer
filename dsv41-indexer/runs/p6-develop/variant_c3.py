"""C3: block_Q queries per tile, sharing one K tile (K reuse)."""
import torch, tilelang
import tilelang.ascend.language as T

H, D, NUM_BLOCKS = 32, 128, 32

@tilelang.jit(target="ascend")
def score_c3(block_q=16, blk_n=128, num_blocks=NUM_BLOCKS):
    m = T.symbolic("m"); n = T.symbolic("n")
    QH = block_q * H
    @T.prim_func
    def main(q: T.Tensor((m * H, D), "bfloat16"),
             k: T.Tensor((n, D), "bfloat16"),
             w: T.Tensor((m * H,), "float32"),
             o: T.Tensor((m, n), "float32")):
        nq = m // block_q
        nt = n // blk_n
        with T.Kernel(num_blocks) as bx:
            for tile in T.Persistent([nq * nt], num_blocks, bx):
                iq = tile // nt
                i1n = tile % nt
                q_l1 = T.alloc_l1((QH, D), "bfloat16")
                k_l1 = T.alloc_l1((blk_n, D), "bfloat16")
                acc = T.alloc_l0c((QH, blk_n), "float32")
                logits_ub = T.alloc_shared((QH, blk_n // 2), "float32")
                w_ub = T.alloc_shared((QH,), "float32")
                out_ub = T.alloc_shared((block_q, blk_n // 2), "float32")
                T.copy(q[iq * QH, 0], q_l1)
                T.copy(k[i1n * blk_n, 0], k_l1)
                T.copy(w[iq * QH], w_ub)
                T.gemm(q_l1, k_l1, acc, transpose_B=True, clear_accum=True)
                T.dual_copy(acc, logits_ub)
                with T.SimtVF(threads=256):
                    for i, j in T.Parallel(block_q, blk_n // 2):
                        out_ub[i, j] = 0.0
                        for hh in T.serial(H):
                            out_ub[i, j] += T.max(logits_ub[i * H + hh, j], 0) * w_ub[i * H + hh]
                T.dual_copy(out_ub, o[iq * block_q : (iq + 1) * block_q,
                                        i1n * blk_n : (i1n + 1) * blk_n])
    return main

def indexer_c3(q, k, w, block_q=16, blk_n=128):
    m, h, d = q.shape
    n = k.shape[0]
    o = torch.empty((m, n), device=q.device, dtype=torch.float32)
    score_c3(block_q, blk_n, NUM_BLOCKS)(q.reshape(-1, d).contiguous(), k.contiguous(),
                                         w.reshape(-1).contiguous(), o)
    return o
