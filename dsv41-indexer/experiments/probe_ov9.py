"""Direction B: give the vector more slack by rotating 3 lg/ob buffers.

Only 2 L0C accumulators fit (2x128KB), so the fixpipe->vector chain has one
iteration of slack.  A 3-deep lg ring lets the vector lag 2 iterations.
UB: 3 x 64KB lg + 3 x 2KB ob = 198KB (fits 248KB).
"""
import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T

M, N, H, D = 1024, 16384, 32, 128
BLK, NB, QG = 512, 28, 2
half = BLK // 2
nchunk = half // 64
nt = N // BLK
ngroups = M // QG
mchunks = 16
gpc = ngroups // mchunks


@tilelang.jit(target="ascend")
def _k(stages: int, nb: int = NB):
    @T.prim_func
    def main(
        q: T.Tensor((M * H, D), "bfloat16"),
        k: T.Tensor((N, D), "bfloat16"),
        w: T.Tensor((M, H), "float32"),
        o: T.Tensor((M * N,), "float32"),
    ):
        with T.Kernel(nb) as bx:
            for t in T.Persistent([nt * mchunks], nb, bx):
                kt = t // mchunks
                mc = t % mchunks
                k_l1 = T.alloc_l1((BLK, D), "bfloat16")
                q_l1a = T.alloc_l1((QG * H, D), "bfloat16")
                q_l1b = T.alloc_l1((QG * H, D), "bfloat16")
                w_a = T.alloc_shared((QG, H), "float32")
                w_b = T.alloc_shared((QG, H), "float32")
                acc0 = T.alloc_l0c((QG * H, BLK), "float32")
                acc1 = T.alloc_l0c((QG * H, BLK), "float32")
                lg = T.alloc_shared((3 * QG * H, half), "float32")
                ob = T.alloc_shared((3 * QG * half,), "float32")

                T.copy(k[kt * BLK, 0], k_l1)
                for gp in T.Pipelined(gpc // 2, num_stages=stages):
                    for acc, off, qb, wb in (
                        (acc0, 0, q_l1a, w_a),
                        (acc1, 1, q_l1b, w_b),
                    ):
                        gi = gp * 2 + off
                        li = gi % 3
                        g = mc * gpc + gi
                        im0 = g * QG
                        T.copy(q[im0 * H, 0], qb)
                        T.copy(w[im0, 0], wb)
                        T.gemm(qb, k_l1, acc, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc, lg[li * QG * H : (li + 1) * QG * H, :])
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for qi in T.unroll(QG):
                                accv = T.simd.alloc_local((nchunk,), "float32")
                                for c in T.unroll(nchunk):
                                    accv[c] = T.simd.vdup(0.0, "float32", full)
                                for j in T.serial(H):
                                    for c in T.unroll(nchunk):
                                        xr = T.simd.vld(lg[li * QG * H + qi * H + j, c * 64])
                                        accv[c] = T.simd.vadd(
                                            accv[c],
                                            T.simd.vmuls(T.simd.vrelu(xr, full), wb[qi, j], full),
                                            full,
                                        )
                                for c in T.unroll(nchunk):
                                    T.simd.vsts(ob[li * QG * half + qi * half + c * 64], accv[c], full)
                        for qi in T.unroll(QG):
                            base = (im0 + qi) * N + kt * BLK
                            T.dual_copy(ob[li * QG * half + qi * half : li * QG * half + (qi + 1) * half], o[base : base + BLK])

    return main


def bench(fn, warmup=5, rep=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


def run(stages):
    q = torch.randn(M * H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(N, D, dtype=torch.bfloat16).npu()
    w = torch.rand(M, H, dtype=torch.float32).npu()
    o = torch.empty((M * N,), dtype=torch.float32).npu()
    fn = _k(stages)
    fn(q, k, w, o)
    torch.npu.synchronize()
    return bench(lambda: fn(q, k, w, o))


if __name__ == "__main__":
    for st in [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "2,3").split(",")]:
        try:
            print(f"lg3 st{st} us {run(st):.1f}", flush=True)
        except Exception as e:
            print(f"lg3 st{st} ERR {str(e)[:150]}", flush=True)
