"""Isolate the cube's idle time: is it the q copy (single-buffered q_l1)?

modes:
  cubeonly  baseline (q_l1 outside loop, single buffer)
  noq       skip the q copy entirely (stale q_l1) -> pure gemm+K
  qin       allocate q_l1/w_ub inside the pipelined loop (auto multi-buffer)
  qin_full  qin + full epilogue/write
"""
import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T

M, N, H, D = 1024, 16384, 32, 128
BLK, NB, QG = 512, 28, 2
half = BLK // 2
nchunk = half // 64
nt = N // BLK
ngroups = M // QG


@tilelang.jit(target="ascend")
def _k(mode: str, stages: int, mchunks: int, nb: int = NB):
    gpc = ngroups // mchunks
    assert gpc * mchunks == ngroups and gpc % 2 == 0, (gpc, mchunks)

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
                w_ub = T.alloc_shared((QG, H), "float32")
                acc0 = T.alloc_l0c((QG * H, BLK), "float32")
                acc1 = T.alloc_l0c((QG * H, BLK), "float32")
                lg0 = T.alloc_shared((QG * H, half), "float32")
                lg1 = T.alloc_shared((QG * H, half), "float32")
                ob0 = T.alloc_shared((QG * half,), "float32")
                ob1 = T.alloc_shared((QG * half,), "float32")

                T.copy(k[kt * BLK, 0], k_l1)
                for gp in T.Pipelined(gpc // 2, num_stages=stages):
                    for acc, lg, ob, off in ((acc0, lg0, ob0, 0), (acc1, lg1, ob1, 1)):
                        g = mc * gpc + gp * 2 + off
                        im0 = g * QG
                        if mode == "qin" or mode == "qin_full":
                            q_l1 = T.alloc_l1((QG * H, D), "bfloat16")
                            w_ub = T.alloc_shared((QG, H), "float32")
                        if mode != "noq":
                            T.copy(q[im0 * H, 0], q_l1)
                            T.copy(w[im0, 0], w_ub)
                        T.gemm(q_l1, k_l1, acc, transpose_B=True, clear_accum=True)
                        if mode != "cubeonly" and mode != "noq":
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
                                                T.simd.vmuls(T.simd.vrelu(xr, full), w_ub[qi, j], full),
                                                full,
                                            )
                                    for c in T.unroll(nchunk):
                                        T.simd.vsts(ob[qi * half + c * 64], accv[c], full)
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


def run(mode, stages, mchunks):
    q = torch.randn(M * H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(N, D, dtype=torch.bfloat16).npu()
    w = torch.rand(M, H, dtype=torch.float32).npu()
    o = torch.empty((M * N,), dtype=torch.float32).npu()
    fn = _k(mode, stages, mchunks)
    fn(q, k, w, o)
    torch.npu.synchronize()
    return bench(lambda: fn(q, k, w, o))


if __name__ == "__main__":
    for mode in (sys.argv[1] if len(sys.argv) > 1 else "cubeonly,noq,qin,qin_full").split(","):
        for mc in [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "16,32").split(",")]:
            for st in [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "4").split(",")]:
                try:
                    print(f"{mode:9s} mc{mc:3d} st{st} us {run(mode, st, mc):.1f}", flush=True)
                except Exception as e:
                    print(f"{mode:9s} mc{mc:3d} st{st} ERR {str(e)[:100]}", flush=True)
