"""C12: C10 + K held in L0B (256-wide halves) so L1->L0B K traffic is per tile, not per row."""
import torch
import tilelang
import tilelang.ascend.language as T

H = 32
D = 128
BLK_N = 512
HALF = 256
NUM_BLOCKS = 28
VL = 64


@tilelang.jit(target="ascend")
def _score_kernel(h: int = H, d: int = D, blk_n: int = BLK_N, num_blocks: int = NUM_BLOCKS,
                  mchunks: int = 1, rows: int = 1):
    m = T.symbolic("m")
    n = T.symbolic("n")
    nchunk = HALF // 2 // VL

    @T.prim_func
    def main(
        q: T.Tensor((m, h, d), "bfloat16"),
        k: T.Tensor((n, d), "bfloat16"),
        w: T.Tensor((m, h), "float32"),
        o: T.Tensor((m * n,), "float32"),
    ):
        nt = n // blk_n
        with T.Kernel(num_blocks) as bx:
            for t in T.Persistent([nt * mchunks], num_blocks, bx):
                kt = t // mchunks
                mc = t % mchunks
                k_l1 = T.alloc_l1((blk_n, d), "bfloat16")
                k_l0b = T.alloc_l0b((HALF, d), "bfloat16")
                q_l1 = T.alloc_l1((h, d), "bfloat16")
                q_l0a = T.alloc_l0a((h, d), "bfloat16")
                acc0 = T.alloc_l0c((h, HALF), "float32")
                acc1 = T.alloc_l0c((h, HALF), "float32")
                lg0 = T.alloc_shared((h, HALF // 2), "float32")
                lg1 = T.alloc_shared((h, HALF // 2), "float32")
                w_ub = T.alloc_shared((h,), "float32")
                ob0 = T.alloc_shared((HALF // 2,), "float32")
                ob1 = T.alloc_shared((HALF // 2,), "float32")

                T.copy(k[kt * blk_n, 0], k_l1)
                for half in T.serial(blk_n // HALF):
                    T.copy(k_l1[half * HALF : (half + 1) * HALF, :], k_l0b)
                    for rp in T.serial(rows // 2):
                        for acc, lg, ob, off in ((acc0, lg0, ob0, 0), (acc1, lg1, ob1, 1)):
                            im = mc * rows + rp * 2 + off
                            T.copy(q[im, 0, 0], q_l1)
                            T.copy(w[im, 0], w_ub)
                            T.copy(q_l1, q_l0a)
                            T.gemm(q_l0a, k_l0b, acc, transpose_B=True, clear_accum=True)
                            T.dual_copy(acc, lg)
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                accv = T.simd.alloc_local((nchunk,), "float32")
                                for c in T.unroll(nchunk):
                                    accv[c] = T.simd.vdup(0.0, "float32", full)
                                for j in T.serial(h):
                                    for c in T.unroll(nchunk):
                                        xr = T.simd.vld(lg[j, c * VL])
                                        accv[c] = T.simd.vadd(
                                            accv[c],
                                            T.simd.vmuls(T.simd.vrelu(xr, full), w_ub[j], full),
                                            full,
                                        )
                                for c in T.unroll(nchunk):
                                    T.simd.vsts(ob[c * VL], accv[c], full)
                            base = im * n + kt * blk_n + half * HALF
                            T.dual_copy(ob, o[base : base + HALF])
                    if rows % 2 == 1:
                        im = mc * rows + rows - 1
                        T.copy(q[im, 0, 0], q_l1)
                        T.copy(w[im, 0], w_ub)
                        T.copy(q_l1, q_l0a)
                        T.gemm(q_l0a, k_l0b, acc0, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc0, lg0)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            accv = T.simd.alloc_local((nchunk,), "float32")
                            for c in T.unroll(nchunk):
                                accv[c] = T.simd.vdup(0.0, "float32", full)
                            for j in T.serial(h):
                                for c in T.unroll(nchunk):
                                    xr = T.simd.vld(lg0[j, c * VL])
                                    accv[c] = T.simd.vadd(
                                        accv[c],
                                        T.simd.vmuls(T.simd.vrelu(xr, full), w_ub[j], full),
                                        full,
                                    )
                            for c in T.unroll(nchunk):
                                T.simd.vsts(ob0[c * VL], accv[c], full)
                        base = im * n + kt * blk_n + half * HALF
                        T.dual_copy(ob0, o[base : base + HALF])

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


def indexer_c12(q, k, weights, compress_lens, apply_mask=True):
    m, h, d = q.shape
    n = k.shape[0]
    assert h == H and d == D, (h, d)
    assert n % BLK_N == 0, n
    nt = n // BLK_N
    mchunks = max(1, min(m, 32))
    assert m % mchunks == 0
    rows = m // mchunks
    logits = torch.empty((m, n), device=q.device, dtype=torch.float32)
    _score_kernel(h, d, BLK_N, NUM_BLOCKS, mchunks, rows)(
        q.contiguous(), k.contiguous(), weights.contiguous(), logits.reshape(-1))
    if apply_mask:
        if not torch.is_tensor(compress_lens):
            compress_lens = torch.full((m,), int(compress_lens), device=q.device, dtype=torch.int32)
        _mask_kernel(4096, NUM_BLOCKS)(logits, compress_lens)
    return logits
