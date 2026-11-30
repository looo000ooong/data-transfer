"""Stage-1 feasibility probe: can per-tile incremental topk work hide in the
score K loop?  Base = probe_rowouter2 (score-only, ~513us @ m1024 n16384).

mode 0 = base (no extra work)
mode 1 = per-tile histogram update (chistv2) into a persistent UB histogram
mode 2 = mode1 + per-tile compact (vcmp+vscatter) into a candidate buffer
"""
import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T
from tvm import tirx

M, N, H, D = 1024, 16384, 32, 128
BLK, NB, QG = 512, 28, 2
half = BLK // 2
nchunk = half // 64
nt = N // BLK
GROUPS_PER_TILE = 2
rows_per_tile = QG * GROUPS_PER_TILE
CAP = 2048


@tilelang.jit(target="ascend")
def _k(stages: int, mode: int, nlg: int = 2, nb: int = NB):
    nrt = M // rows_per_tile

    @T.prim_func
    def main(
        q: T.Tensor((M * H, D), "bfloat16"),
        k: T.Tensor((N, D), "bfloat16"),
        w: T.Tensor((M, H), "float32"),
        o: T.Tensor((M * N,), "float32"),
        hist_out: T.Tensor((M, 128), "uint16"),
        cv_out: T.Tensor((M * CAP,), "float32"),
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
                hist_ub = T.alloc_shared((rows_per_tile * 128,), "uint16")
                cv_ub = T.alloc_shared((CAP,), "float32")
                run_ub = T.alloc_shared((64,), "int32")

                T.copy(q[im0 * H, 0], q_l1a)
                T.copy(q[(im0 + QG) * H, 0], q_l1b)
                T.copy(w[im0, 0], w_a)
                T.copy(w[im0 + QG, 0], w_b)
                if mode >= 1:
                    with T.SimdVF():
                        m16 = T.simd.pset(16)
                        z = T.simd.vdup(T.uint16(0), "uint16")
                        for r in T.unroll(rows_per_tile):
                            T.simd.vsts(hist_ub[r * 128], z, m16, dist="NORM_B16")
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
                        if mode >= 1:
                            with T.SimdVF():
                                m16 = T.simd.pset(16)
                                m8m4 = T.simd.pset(8, "PAT_M4")
                                for qi in T.unroll(QG):
                                    hv = T.simd.alloc_var("uint16")
                                    hv = T.simd.vld(hist_ub[(roff + qi) * 128], dist="NORM_B16")
                                    for c in T.unroll(nchunk):
                                        x = T.simd.vld(ob[qi * half + c * 64], dist="NORM")
                                        y = T.simd.vmins(T.simd.vmaxs(T.simd.vmuls(x, 0.001), T.float32(0.0)), T.float32(127.0))
                                        s16 = T.simd.vcvt(y, "int16", round="ROUND_Z")
                                        b8 = T.simd.vcvt(s16, "uint8")
                                        T.simd.chistv2(hv, b8, m8m4, bin=0)
                                    T.simd.vsts(hist_ub[(roff + qi) * 128], hv, m16, dist="NORM_B16")
                        if mode >= 2:
                            with T.SimdVF():
                                runv = T.simd.alloc_var("int32")
                                runv = T.simd.vdup(T.int32(0), "int32")
                                thr = T.simd.vdup(T.float32(0.5), "float32")
                                for qi in T.unroll(QG):
                                    for c in T.unroll(nchunk):
                                        x = T.simd.vld(ob[qi * half + c * 64], dist="NORM")
                                        mk = T.simd.vcmp(x, thr, op="ge")
                                        pos = T.simd.vusqz(mk, "int32")
                                        if mode == 2:
                                            offi = T.simd.vadd(pos, runv)
                                        else:
                                            offi = pos
                                        off = tirx.reinterpret("uint32x64", offi)
                                        T.simd.vscatter(x, cv_ub[0], off, mk)
                                        if mode == 2:
                                            one = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), mk)
                                            runv = T.simd.vadd(runv, T.simd.vdupv(T.simd.vcadd(one), pos="POS_LOWEST"))
                                if mode == 2:
                                    T.simd.vsts(run_ub[0], runv, dist="NORM_B32")
                        for qi in T.unroll(QG):
                            base = (im0 + roff + qi) * N + kt * BLK
                            T.dual_copy(ob[qi * half : (qi + 1) * half], o[base : base + BLK])
                if mode >= 1:
                    T.copy(hist_ub, hist_out[im0:im0 + rows_per_tile, 0:128])
                if mode >= 2:
                    T.copy(cv_ub, cv_out[im0 * CAP:im0 * CAP + CAP])

    return main


def bench(fn, warmup=5, rep=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


def run(stages, mode):
    q = torch.randn(M * H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(N, D, dtype=torch.bfloat16).npu()
    w = torch.rand(M, H, dtype=torch.float32).npu()
    o = torch.empty((M * N,), dtype=torch.float32).npu()
    ho = torch.zeros((M, 128), dtype=torch.uint16).npu()
    co = torch.zeros((M * CAP,), dtype=torch.float32).npu()
    fn = _k(stages, mode)
    fn(q, k, w, o, ho, co)
    torch.npu.synchronize()
    return bench(lambda: fn(q, k, w, o, ho, co))


if __name__ == "__main__":
    for mode in [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0,1,2").split(",")]:
        for st in [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "2").split(",")]:
            try:
                print(f"incr_hist mode{mode} st{st} us {run(st, mode):.1f}", flush=True)
            except Exception as e:
                print(f"incr_hist mode{mode} st{st} ERR {str(e)[:160]}", flush=True)
