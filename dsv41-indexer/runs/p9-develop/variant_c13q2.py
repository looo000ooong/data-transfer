"""C13: block_Q=4 (M=128 GEMM) + K resident in L0B."""
import torch
import tilelang
import tilelang.ascend.language as T

H = 32
D = 128
BLK_N = 256
NUM_BLOCKS = 28
VL = 64
QG = 2


@tilelang.jit(target="ascend")
def _score_kernel(h: int = H, d: int = D, blk_n: int = BLK_N, num_blocks: int = NUM_BLOCKS,
                  mchunks: int = 1, gpc: int = 1, qg: int = QG):
    m = T.symbolic("m")
    n = T.symbolic("n")
    half = blk_n // 2
    nchunk = half // VL

    @T.prim_func
    def main(
        q: T.Tensor((m * h, d), "bfloat16"),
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
                k_l0b = T.alloc_l0b((blk_n, d), "bfloat16")
                q_l1 = T.alloc_l1((qg * h, d), "bfloat16")
                q_l0a = T.alloc_l0a((qg * h, d), "bfloat16")
                acc0 = T.alloc_l0c((qg * h, blk_n), "float32")
                acc1 = T.alloc_l0c((qg * h, blk_n), "float32")
                lg0 = T.alloc_shared((qg * h, half), "float32")
                lg1 = T.alloc_shared((qg * h, half), "float32")
                w_ub = T.alloc_shared((qg, h), "float32")
                ob0 = T.alloc_shared((qg * half,), "float32")
                ob1 = T.alloc_shared((qg * half,), "float32")

                T.copy(k[kt * blk_n, 0], k_l1)
                T.copy(k_l1, k_l0b)
                for gp in T.serial(gpc // 2):
                    for acc, lg, ob, off in ((acc0, lg0, ob0, 0), (acc1, lg1, ob1, 1)):
                        g = mc * gpc + gp * 2 + off
                        im0 = g * qg
                        T.copy(q[im0 * h, 0], q_l1)
                        T.copy(w[im0, 0], w_ub)
                        T.copy(q_l1, q_l0a)
                        T.gemm(q_l0a, k_l0b, acc, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc, lg)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for qi in T.unroll(qg):
                                accv = T.simd.alloc_local((nchunk,), "float32")
                                for c in T.unroll(nchunk):
                                    accv[c] = T.simd.vdup(0.0, "float32", full)
                                for j in T.serial(h):
                                    for c in T.unroll(nchunk):
                                        xr = T.simd.vld(lg[qi * h + j, c * VL])
                                        accv[c] = T.simd.vadd(
                                            accv[c],
                                            T.simd.vmuls(T.simd.vrelu(xr, full), w_ub[qi, j], full),
                                            full,
                                        )
                                for c in T.unroll(nchunk):
                                    T.simd.vsts(ob[qi * half + c * VL], accv[c], full)
                        for qi in T.unroll(qg):
                            base = (im0 + qi) * n + kt * blk_n
                            T.dual_copy(ob[qi * half : (qi + 1) * half], o[base : base + blk_n])
                if gpc % 2 == 1:
                    g = mc * gpc + gpc - 1
                    im0 = g * qg
                    T.copy(q[im0 * h, 0], q_l1)
                    T.copy(w[im0, 0], w_ub)
                    T.copy(q_l1, q_l0a)
                    T.gemm(q_l0a, k_l0b, acc0, transpose_B=True, clear_accum=True)
                    T.dual_copy(acc0, lg0)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        for qi in T.unroll(qg):
                            accv = T.simd.alloc_local((nchunk,), "float32")
                            for c in T.unroll(nchunk):
                                accv[c] = T.simd.vdup(0.0, "float32", full)
                            for j in T.serial(h):
                                for c in T.unroll(nchunk):
                                    xr = T.simd.vld(lg0[qi * h + j, c * VL])
                                    accv[c] = T.simd.vadd(
                                        accv[c],
                                        T.simd.vmuls(T.simd.vrelu(xr, full), w_ub[qi, j], full),
                                        full,
                                    )
                            for c in T.unroll(nchunk):
                                T.simd.vsts(ob0[qi * half + c * VL], accv[c], full)
                    for qi in T.unroll(qg):
                        base = (im0 + qi) * n + kt * blk_n
                        T.dual_copy(ob0[qi * half : (qi + 1) * half], o[base : base + blk_n])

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


def indexer_c13q2(q, k, weights, compress_lens, apply_mask=True):
    m, h, d = q.shape
    n = k.shape[0]
    assert h == H and d == D, (h, d)
    assert n % BLK_N == 0, n
    assert m % QG == 0, m
    nt = n // BLK_N
    ngroups = m // QG
    want = max(1, 224 // nt)
    mchunks = 1
    while mchunks * 2 <= min(ngroups, want):
        mchunks *= 2
    assert ngroups % mchunks == 0
    gpc = ngroups // mchunks
    logits = torch.empty((m, n), device=q.device, dtype=torch.float32)
    _score_kernel(h, d, BLK_N, NUM_BLOCKS, mchunks, gpc, QG)(
        q.reshape(m * h, d).contiguous(), k.contiguous(), weights.contiguous(), logits.reshape(-1))
    if apply_mask:
        if not torch.is_tensor(compress_lens):
            compress_lens = torch.full((m,), int(compress_lens), device=q.device, dtype=torch.int32)
        _mask_kernel(4096, NUM_BLOCKS)(logits, compress_lens)
    return logits
