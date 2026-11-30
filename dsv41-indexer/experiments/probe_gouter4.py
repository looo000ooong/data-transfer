"""Group-outer score, qg=4 (M=128), single accumulator, no topk.

Group-outer only ever uses one L0C accumulator, so M=128 (acc 128x512 fp32 =
256KB = whole L0C) is affordable.  That halves the number of row groups
(512 -> 256) and therefore halves the K re-read (2GB -> 1GB).  If the K re-read
is the fusion blocker, this should drop well below 704.
"""
import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T

M, N, H, D = 1024, 16384, 32, 128
BLK, NB = 512, 28
half = BLK // 2
nchunk = half // 64
nt = N // BLK


@tilelang.jit(target="ascend")
def _k(qg: int, stages: int, nb: int = NB):
    ngroups = M // qg
    assert qg * H * BLK * 4 <= 256 * 1024, "L0C overflow"

    @T.prim_func
    def main(
        q: T.Tensor((M * H, D), "bfloat16"),
        k: T.Tensor((N, D), "bfloat16"),
        w: T.Tensor((M, H), "float32"),
        o: T.Tensor((M * N,), "float32"),
    ):
        with T.Kernel(nb) as bx:
            for g in T.Persistent([ngroups], nb, bx):
                im0 = g * qg
                q_l1 = T.alloc_l1((qg * H, D), "bfloat16")
                w_ub = T.alloc_shared((qg, H), "float32")
                acc0 = T.alloc_l0c((qg * H, BLK), "float32")
                lg0 = T.alloc_shared((qg * H, half), "float32")
                ob0 = T.alloc_shared((qg * half,), "float32")
                T.copy(q[im0 * H, 0], q_l1)
                T.copy(w[im0, 0], w_ub)
                for kt in T.Pipelined(nt, num_stages=stages):
                    k_l1 = T.alloc_l1((BLK, D), "bfloat16")
                    T.copy(k[kt * BLK, 0], k_l1)
                    T.gemm(q_l1, k_l1, acc0, transpose_B=True, clear_accum=True)
                    T.dual_copy(acc0, lg0)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        for qi in T.unroll(qg):
                            accv = T.simd.alloc_local((nchunk,), "float32")
                            for c in T.unroll(nchunk):
                                accv[c] = T.simd.vdup(0.0, "float32", full)
                            for j in T.serial(H):
                                for c in T.unroll(nchunk):
                                    xr = T.simd.vld(lg0[qi * H + j, c * 64])
                                    accv[c] = T.simd.vadd(
                                        accv[c],
                                        T.simd.vmuls(T.simd.vrelu(xr, full), w_ub[qi, j], full),
                                        full,
                                    )
                            for c in T.unroll(nchunk):
                                T.simd.vsts(ob0[qi * half + c * 64], accv[c], full)
                    for qi in T.unroll(qg):
                        base = (im0 + qi) * N + kt * BLK
                        T.dual_copy(ob0[qi * half : (qi + 1) * half], o[base : base + BLK])

    return main


def bench(fn, warmup=5, rep=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


def run(qg, stages):
    q = torch.randn(M * H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(N, D, dtype=torch.bfloat16).npu()
    w = torch.rand(M, H, dtype=torch.float32).npu()
    o = torch.empty((M * N,), dtype=torch.float32).npu()
    fn = _k(qg, stages)
    fn(q, k, w, o)
    torch.npu.synchronize()
    return bench(lambda: fn(q, k, w, o))


if __name__ == "__main__":
    for qg in [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "2,4").split(",")]:
        for st in [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "2").split(",")]:
            try:
                print(f"gouter qg{qg} st{st} us {run(qg, st):.1f}", flush=True)
            except Exception as e:
                print(f"gouter qg{qg} st{st} ERR {str(e)[:120]}", flush=True)
