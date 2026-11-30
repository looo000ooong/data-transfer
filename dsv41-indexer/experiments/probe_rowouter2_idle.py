"""Row-outer score, 2 row-groups (2 rows each) per K tile.

This is the K-outer inner body moved to a row-outer loop: each K tile is
reused for 4 rows (2 groups x 2 rows), so the K re-read is 1GB instead of 2GB,
while keeping blk_n=512 (1KB lg stride) and two accumulators (ping-pong).
This is the structure a fusible row-outer kernel would need.
"""
import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T

M, N, H, D = 1024, 16384, 32, 128
BLK, NB, QG = 512, 28, 2
half = BLK // 2
nchunk = half // 64
nt = N // BLK
GROUPS_PER_TILE = 2          # 2 groups x QG rows = 4 rows per K tile


@tilelang.jit(target="ascend")
def _k(stages: int, nlg: int = 2, nb: int = NB, dn: int = 0):
    rows_per_tile = QG * GROUPS_PER_TILE
    nrt = M // rows_per_tile

    @T.prim_func
    def main(
        q: T.Tensor((M * H, D), "bfloat16"),
        k: T.Tensor((N, D), "bfloat16"),
        w: T.Tensor((M, H), "float32"),
        o: T.Tensor((M * N,), "float32"),
        s: T.Tensor((NB * 256,), "float32"),
    ):
        with T.Kernel(nb) as bx:
            for g in T.Persistent([nrt], nb, bx):
                im0 = g * rows_per_tile
                q_l1a = T.alloc_l1((QG * H, D), "bfloat16")
                q_l1b = T.alloc_l1((QG * H, D), "bfloat16")
                w_a = T.alloc_shared((QG, H), "float32")
                w_b = T.alloc_shared((QG, H), "float32")
                acc0 = T.alloc_l0c((QG * H, BLK), "float32")
                acc1 = T.alloc_l0c((QG * H, BLK), "float32")
                lg0 = T.alloc_shared((QG * H, half), "float32")
                lg1 = T.alloc_shared((QG * H, half), "float32") if nlg == 2 else lg0
                ob0 = T.alloc_shared((QG * half,), "float32")
                ob1 = T.alloc_shared((QG * half,), "float32")
                dbuf = T.alloc_shared((nchunk * 64,), "float32")
                T.copy(q[im0 * H, 0], q_l1a)
                T.copy(q[(im0 + QG) * H, 0], q_l1b)
                T.copy(w[im0, 0], w_a)
                T.copy(w[im0 + QG, 0], w_b)
                for kt in T.Pipelined(nt, num_stages=stages):
                    k_l1 = T.alloc_l1((BLK, D), "bfloat16")
                    T.copy(k[kt * BLK, 0], k_l1)
                    for acc, lg, ob, qb, wb, roff in (
                        (acc0, lg0, ob0, q_l1a, w_a, 0),
                        (acc1, lg1, ob1, q_l1b, w_b, QG),
                    ):
                        T.gemm(qb, k_l1, acc, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc, lg)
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
                            if dn > 0:
                                accd = T.simd.alloc_local((nchunk,), "float32")
                                for c in T.unroll(nchunk):
                                    accd[c] = T.simd.vdup(0.0, "float32", full)
                                for d in T.serial(dn):
                                    for c in T.unroll(nchunk):
                                        xd = T.simd.vld(lg[0, c * 64])
                                        accd[c] = T.simd.vadd(accd[c], xd, full)
                                for c in T.unroll(nchunk):
                                    T.simd.vsts(dbuf[c * 64], accd[c], full)
                        for qi in T.unroll(QG):
                            base = (im0 + roff + qi) * N + kt * BLK
                            T.dual_copy(ob[qi * half : (qi + 1) * half], o[base : base + BLK])
                T.copy(dbuf, s[bx * 256 : bx * 256 + nchunk * 64])

    return main


def bench(fn, warmup=5, rep=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


def run(stages, nlg, dn):
    q = torch.randn(M * H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(N, D, dtype=torch.bfloat16).npu()
    w = torch.rand(M, H, dtype=torch.float32).npu()
    o = torch.empty((M * N,), dtype=torch.float32).npu()
    s = torch.zeros((NB * 256,), dtype=torch.float32).npu()
    fn = _k(stages, nlg, dn=dn)
    fn(q, k, w, o, s)
    torch.npu.synchronize()
    return bench(lambda: fn(q, k, w, o, s))


if __name__ == "__main__":
    for dn in [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0").split(",")]:
        for st in [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "2").split(",")]:
            try:
                print(f"rowouter2 dn{dn} st{st} us {run(st, 2, dn):.1f}", flush=True)
            except Exception as e:
                print(f"rowouter2 dn{dn} st{st} ERR {str(e)[:120]}", flush=True)
