"""CV-overlap ablation probe built from the real score kernel.

Fixed shape m=1024, n=16384.  Modes remove one stage at a time so we can see
which pipe pair fails to overlap:
  full      gemm + fixpipe(L0C->UB) + 4-op epilogue + UB->GM write
  nofix     no fixpipe (epilogue reads stale lg)
  novec     no epilogue (writes uninitialised ob)
  nowrite   no UB->GM write
  cubeonly  gemm only
  vec3      epilogue with vaxpy (3 ops: vld+vrelu+vaxpy)
  vec2      epilogue with 2 ops (vld+vrelu+vadd)
  vec1      epilogue with 1 op  (vld+vadd)
"""
import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T

M, N, H, D = 1024, 16384, 32, 128
BLK, NB, QG = 512, 28, 2
half = BLK // 2
nchunk = half // 64
nt = N // BLK
mchunks = 32
gpc = (M // QG) // mchunks


@tilelang.jit(target="ascend")
def _k(mode: str, stages: int, nb: int = NB):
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
                q_l1 = T.alloc_l1((QG * H, D), "bfloat16")
                acc0 = T.alloc_l0c((QG * H, BLK), "float32")
                acc1 = T.alloc_l0c((QG * H, BLK), "float32")
                lg0 = T.alloc_shared((QG * H, half), "float32")
                lg1 = T.alloc_shared((QG * H, half), "float32")
                w_ub = T.alloc_shared((QG, H), "float32")
                ob0 = T.alloc_shared((QG * half,), "float32")
                ob1 = T.alloc_shared((QG * half,), "float32")

                T.copy(k[kt * BLK, 0], k_l1)
                for gp in T.Pipelined(gpc // 2, num_stages=stages):
                    for acc, lg, ob, off in ((acc0, lg0, ob0, 0), (acc1, lg1, ob1, 1)):
                        g = mc * gpc + gp * 2 + off
                        im0 = g * QG
                        T.copy(q[im0 * H, 0], q_l1)
                        T.copy(w[im0, 0], w_ub)
                        T.gemm(q_l1, k_l1, acc, transpose_B=True, clear_accum=True)
                        if mode != "nofix" and mode != "cubeonly":
                            T.dual_copy(acc, lg)
                        if mode != "novec" and mode != "cubeonly":
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                for qi in T.unroll(QG):
                                    accv = T.simd.alloc_local((nchunk,), "float32")
                                    for c in T.unroll(nchunk):
                                        accv[c] = T.simd.vdup(0.0, "float32", full)
                                    for j in T.serial(H):
                                        for c in T.unroll(nchunk):
                                            xr = T.simd.vld(lg[qi * H + j, c * 64])
                                            if mode == "full":
                                                accv[c] = T.simd.vadd(
                                                    accv[c],
                                                    T.simd.vmuls(T.simd.vrelu(xr, full), w_ub[qi, j], full),
                                                    full,
                                                )
                                            elif mode == "vec3":
                                                T.simd.vaxpy(accv[c], T.simd.vrelu(xr, full), w_ub[qi, j], full)
                                            elif mode == "vec2":
                                                accv[c] = T.simd.vadd(accv[c], T.simd.vrelu(xr, full), full)
                                            else:  # vec1
                                                accv[c] = T.simd.vadd(accv[c], xr, full)
                                    for c in T.unroll(nchunk):
                                        T.simd.vsts(ob[qi * half + c * 64], accv[c], full)
                        if mode != "nowrite" and mode != "cubeonly":
                            for qi in T.unroll(QG):
                                base = (im0 + qi) * N + kt * BLK
                                T.dual_copy(ob[qi * half : (qi + 1) * half], o[base : base + BLK])

    return main


def bench(fn, warmup=5, rep=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


def run(mode, stages):
    q = torch.randn(M * H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(N, D, dtype=torch.bfloat16).npu()
    w = torch.rand(M, H, dtype=torch.float32).npu()
    o = torch.empty((M * N,), dtype=torch.float32).npu()
    fn = _k(mode, stages)
    fn(q, k, w, o)
    torch.npu.synchronize()
    return bench(lambda: fn(q, k, w, o))


if __name__ == "__main__":
    modes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["full"]
    stages = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    for md in modes:
        try:
            print(f"{md:9s} st{stages} us {run(md, stages):.1f}", flush=True)
        except Exception as e:
            print(f"{md:9s} st{stages} ERR {str(e)[:100]}", flush=True)
