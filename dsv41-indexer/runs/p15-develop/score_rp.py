"""Row-parallel score kernel (fusion step 1, go/no-go)."""
import sys, torch, tilelang
import tilelang.ascend.language as T
from tvm import tirx
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
import indexer_fwd_v41 as base

H = 32
D = 128
VL = 64
NUM_BLOCKS = 28
QG = 2
S2 = 512


@tilelang.jit(target="ascend")
def _score_rp(h=H, d=D, s2=S2, num_blocks=NUM_BLOCKS, qg=QG):
    m = T.symbolic("m")
    n = T.symbolic("n")
    half = s2 // 2
    nchunk = half // VL

    @T.prim_func
    def main(
        q: T.Tensor((m * h, d), "bfloat16"),
        k: T.Tensor((n, d), "bfloat16"),
        w: T.Tensor((m, h), "float32"),
        o: T.Tensor((m * n,), "float32"),
    ):
        nt = n // s2
        ngroups = m // qg
        gpb = (ngroups + num_blocks - 1) // num_blocks
        with T.Kernel(num_blocks) as bx:
            k_l1 = T.alloc_l1((s2, d), "bfloat16")
            q_l1 = T.alloc_l1((qg * h, d), "bfloat16")
            acc0 = T.alloc_l0c((qg * h, s2), "float32")
            acc1 = T.alloc_l0c((qg * h, s2), "float32")
            lg0 = T.alloc_shared((qg * h, half), "float32")
            lg1 = T.alloc_shared((qg * h, half), "float32")
            w_ub = T.alloc_shared((qg, h), "float32")
            ob0 = T.alloc_shared((qg * half,), "float32")
            ob1 = T.alloc_shared((qg * half,), "float32")
            for kt in T.serial(nt):
                T.copy(k[kt * s2, 0], k_l1)
                for gi in T.Pipelined(gpb // 2, num_stages=4):
                    for acc, lg, ob, off in ((acc0, lg0, ob0, 0), (acc1, lg1, ob1, 1)):
                        g = bx + (gi * 2 + off) * num_blocks
                        if g < ngroups:
                            im0 = g * qg
                            T.copy(q[im0 * h, 0], q_l1)
                            T.copy(w[im0, 0], w_ub)
                            T.gemm(q_l1, k_l1, acc, transpose_B=True, clear_accum=True)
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
                                base_ = (im0 + qi) * n + kt * s2
                                T.dual_copy(ob[qi * half : (qi + 1) * half], o[base_ : base_ + s2])
                if gpb % 2 == 1:
                    g = bx + (gpb - 1) * num_blocks
                    if g < ngroups:
                        im0 = g * qg
                        T.copy(q[im0 * h, 0], q_l1)
                        T.copy(w[im0, 0], w_ub)
                        T.gemm(q_l1, k_l1, acc0, transpose_B=True, clear_accum=True)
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
                            base_ = (im0 + qi) * n + kt * s2
                            T.dual_copy(ob0[qi * half : (qi + 1) * half], o[base_ : base_ + s2])

    return main


def indexer_fwd_v41_rp(q, k, weights, compress_lens, apply_mask=True):
    m, h, d = q.shape
    n = k.shape[0]
    logits = torch.empty((m, n), device=q.device, dtype=torch.float32)
    if m >= QG:
        _score_rp(h, d, S2, NUM_BLOCKS, QG)(
            q.reshape(m * h, d).contiguous(), k.contiguous(), weights.contiguous(), logits.reshape(-1))
    else:
        base._score_kernel_small(h, d, base.BLK_N_SMALL, base.NUM_BLOCKS, 1, m)(
            q.contiguous(), k.contiguous(), weights.contiguous(), logits.reshape(-1))
    if apply_mask:
        if not torch.is_tensor(compress_lens):
            compress_lens = torch.full((m,), int(compress_lens), device=q.device, dtype=torch.int32)
        base._mask_kernel(4096, base.NUM_BLOCKS)(logits, compress_lens)
    return logits
