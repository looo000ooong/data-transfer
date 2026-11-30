"""Row-outer score: GEMM tile = 256 (fast fixpipe) but epilogue window = 512
(low per-iteration overhead). Two blk256 GEMMs per K tile, each N-split into a
128-wide slice of a 256-wide lg; epilogue processes the full 256 per AIV.

If this works: fixpipe ~246 (blk256 speed) AND epilogue ~372 (blk512 speed).
"""
import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T

M, N, H, D = 1024, 16384, 32, 128
BLK, NB, QG = 512, 28, 2      # K tile / grid / rows per group
GBLK = 256                    # GEMM tile
half = BLK // 2               # 256 per AIV (epilogue window)
ghalf = GBLK // 2             # 128 per AIV per GEMM
nchunk = half // 64           # 4
nt = N // BLK                 # 32
GROUPS_PER_TILE = 2


@tilelang.jit(target="ascend")
def _k(stages: int, nlg: int = 2, nb: int = NB):
    rows_per_tile = QG * GROUPS_PER_TILE
    nrt = M // rows_per_tile

    @T.prim_func
    def main(
        q: T.Tensor((M * H, D), "bfloat16"),
        k: T.Tensor((N, D), "bfloat16"),
        w: T.Tensor((M, H), "float32"),
        o: T.Tensor((M * N,), "float32"),
    ):
        with T.Kernel(nb) as bx:
            for g in T.Persistent([nrt], nb, bx):
                im0 = g * rows_per_tile
                q_l1a = T.alloc_l1((QG * H, D), "bfloat16")
                q_l1b = T.alloc_l1((QG * H, D), "bfloat16")
                w_a = T.alloc_shared((QG, H), "float32")
                w_b = T.alloc_shared((QG, H), "float32")
                acc0 = T.alloc_l0c((QG * H, GBLK), "float32")
                acc1 = T.alloc_l0c((QG * H, GBLK), "float32")
                lg0 = T.alloc_shared((QG * H, half), "float32")
                lg1 = T.alloc_shared((QG * H, half), "float32") if nlg == 2 else lg0
                ob0 = T.alloc_shared((QG * half,), "float32")
                ob1 = T.alloc_shared((QG * half,), "float32")
                T.copy(q[im0 * H, 0], q_l1a)
                T.copy(q[(im0 + QG) * H, 0], q_l1b)
                T.copy(w[im0, 0], w_a)
                T.copy(w[im0 + QG, 0], w_b)
                for kt in T.Pipelined(nt, num_stages=stages):
                    k_l1a = T.alloc_l1((GBLK, D), "bfloat16")
                    k_l1b = T.alloc_l1((GBLK, D), "bfloat16")
                    T.copy(k[kt * BLK, 0], k_l1a)
                    T.copy(k[kt * BLK + GBLK, 0], k_l1b)
                    for acc, lg, ob, qb, wb, roff in (
                        (acc0, lg0, ob0, q_l1a, w_a, 0),
                        (acc1, lg1, ob1, q_l1b, w_b, QG),
                    ):
                        T.gemm(qb, k_l1a, acc, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc, lg[:, 0:ghalf])
                        T.gemm(qb, k_l1b, acc, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc, lg[:, ghalf:half])
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for qi in T.unroll(QG):
                                accv = T.simd.alloc_local((nchunk,), "float32")
                                for c in T.unroll(nchunk):
                                    accv[c] = T.simd.vdup(0.0, "float32", full)
                                for j in T.serial(H):
                                    for c in T.unroll(nchunk):
                                        xr = T.simd.vld(lg[qi * H + j, c * 64])
                                        accv[c] = T.simd.vadd(
                                            accv[c],
                                            T.simd.vmuls(T.simd.vrelu(xr, full), wb[qi, j], full),
                                            full,
                                        )
                                for c in T.unroll(nchunk):
                                    T.simd.vsts(ob[qi * half + c * 64], accv[c], full)
                        for qi in T.unroll(QG):
                            base = (im0 + roff + qi) * N + kt * BLK
                            T.dual_copy(ob[qi * half : qi * half + ghalf], o[base : base + GBLK])
                            T.dual_copy(ob[qi * half + ghalf : (qi + 1) * half], o[base + GBLK : base + BLK])

    return main


def bench(fn, warmup=5, rep=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


def run(stages, nlg):
    q = torch.randn(M * H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(N, D, dtype=torch.bfloat16).npu()
    w = torch.rand(M, H, dtype=torch.float32).npu()
    o = torch.empty((M * N,), dtype=torch.float32).npu()
    fn = _k(stages, nlg)
    fn(q, k, w, o)
    torch.npu.synchronize()
    return bench(lambda: fn(q, k, w, o))


if __name__ == "__main__":
    for nlg in [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "2").split(",")]:
        for st in [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "2").split(",")]:
            try:
                print(f"split nlg{nlg} st{st} us {run(st, nlg):.1f}", flush=True)
            except Exception as e:
                print(f"split nlg{nlg} st{st} ERR {str(e)[:160]}", flush=True)
