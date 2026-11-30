"""C4: SimdVF epilogue + row-wise mask. Same host contract as C2."""
import torch
import tilelang
import tilelang.ascend.language as T

H = 32
D = 128
BLK_N = 512
NUM_BLOCKS = 32
VL = 64  # fp32 lanes per vector register


@tilelang.jit(target="ascend")
def _score_kernel(h: int = H, d: int = D, blk_n: int = BLK_N, num_blocks: int = NUM_BLOCKS):
    m = T.symbolic("m")
    n = T.symbolic("n")
    nchunk = blk_n // 2 // VL

    @T.prim_func
    def main(
        q: T.Tensor((m, h, d), "bfloat16"),
        k: T.Tensor((n, d), "bfloat16"),
        w: T.Tensor((m, h), "float32"),
        o: T.Tensor((m * n,), "float32"),
    ):
        nt = n // blk_n
        with T.Kernel(num_blocks) as bx:
            for tile in T.Persistent([m * nt], num_blocks, bx):
                im = tile // nt
                i1n = tile % nt
                k_l1 = T.alloc_l1((blk_n, d), "bfloat16")
                q_l1 = T.alloc_l1((h, d), "bfloat16")
                acc = T.alloc_l0c((h, blk_n), "float32")
                logits_ub = T.alloc_shared((h, blk_n // 2), "float32")
                w_ub = T.alloc_shared((h,), "float32")
                out_ub = T.alloc_shared((blk_n // 2,), "float32")

                T.copy(k[i1n * blk_n, 0], k_l1)
                T.copy(q[im, 0, 0], q_l1)
                T.copy(w[im, 0], w_ub)
                T.gemm(q_l1, k_l1, acc, transpose_B=True, clear_accum=True)
                T.dual_copy(acc, logits_ub)
                T.ascend_pipe_barrier("PIPE_ALL")
                with T.SimdVF():
                    full = T.simd.pset(32)
                    accv = T.simd.alloc_local((nchunk,), "float32")
                    for c in T.unroll(nchunk):
                        accv[c] = T.simd.vdup(0.0, "float32", full)
                    for j in T.serial(h):
                        for c in T.unroll(nchunk):
                            x = T.simd.vld(logits_ub[j, c * VL])
                            accv[c] = T.simd.vadd(
                                accv[c],
                                T.simd.vmuls(T.simd.vrelu(x, full), w_ub[j], full),
                                full,
                            )
                    for c in T.unroll(nchunk):
                        T.simd.vsts(out_ub[c * VL], accv[c], full)
                T.ascend_pipe_barrier("PIPE_ALL")
                base = im * n + i1n * blk_n
                T.dual_copy(out_ub, o[base : base + blk_n])

    return main


@tilelang.jit(target="ascend")
def _mask_kernel(tile: int = 4096, num_blocks: int = NUM_BLOCKS):
    m = T.symbolic("m")
    n = T.symbolic("n")

    @T.prim_func
    def main(
        o: T.Tensor((m, n), "float32"),
        cl: T.Tensor((m,), "int32"),
    ):
        with T.Kernel(num_blocks) as bx:
            neg_ub = T.alloc_shared((tile,), "float32")
            with T.SimdVF():
                full = T.simd.pset(32)
                neg = T.simd.vdup(-T.infinity("float32"), "float32", full)
                for c in T.unroll(tile // VL):
                    T.simd.vsts(neg_ub[c * VL], neg, full)
            for row in T.Persistent([m], num_blocks, bx):
                start = cl[row]
                if start < n:
                    c0 = T.ceildiv(start, tile)
                    for c in T.serial(c0, n // tile):
                        T.copy(neg_ub, o[row, c * tile : (c + 1) * tile])
                    for i in T.serial(start, T.min(c0 * tile, n)):
                        o[row, i] = -T.infinity("float32")

    return main


def indexer_c4(q, k, weights, compress_lens, apply_mask=True):
    m, h, d = q.shape
    n = k.shape[0]
    assert h == H and d == D, (h, d)
    assert n % BLK_N == 0, n
    logits = torch.empty((m, n), device=q.device, dtype=torch.float32)
    _score_kernel(h, d, BLK_N, NUM_BLOCKS)(q.contiguous(), k.contiguous(), weights.contiguous(), logits.reshape(-1))
    if apply_mask:
        if not torch.is_tensor(compress_lens):
            compress_lens = torch.full((m,), int(compress_lens), device=q.device, dtype=torch.int32)
        _mask_kernel(4096, NUM_BLOCKS)(logits, compress_lens)
    return logits
