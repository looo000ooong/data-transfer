"""Deeper accumulator ping-pong (L0C-bound) + epilogue op count.

nacc=2,blk=512 : 2 x 128KB = L0C full (current)
nacc=4,blk=256 : 4 x  64KB = L0C full, 3-iteration slack for the vector
modes: full (4 ops) | vec2 (2 ops)
"""
import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T

M, N, H, D = 1024, 16384, 32, 128
NB = 28


@tilelang.jit(target="ascend")
def _k(mode: str, stages: int, mchunks: int, qg: int, blk: int, nacc: int, nb: int = NB):
    m = T.symbolic("m")
    n = T.symbolic("n")
    half = blk // 2
    nchunk = half // 64
    nt = n // blk
    ngroups = M // qg
    gpc = ngroups // mchunks
    assert gpc * mchunks == ngroups and gpc % nacc == 0, (gpc, mchunks, qg, blk, nacc)
    assert qg * H * blk * 4 * nacc <= 256 * 1024, "L0C overflow"

    @T.prim_func
    def main(
        q: T.Tensor((m * H, D), "bfloat16"),
        k: T.Tensor((n, D), "bfloat16"),
        w: T.Tensor((m, H), "float32"),
        o: T.Tensor((m * n,), "float32"),
    ):
        with T.Kernel(nb) as bx:
            for t in T.Persistent([nt * mchunks], nb, bx):
                kt = t // mchunks
                mc = t % mchunks
                k_l1 = T.alloc_l1((blk, D), "bfloat16")
                q_l1 = [T.alloc_l1((qg * H, D), "bfloat16") for _ in range(nacc)]
                w_s = [T.alloc_shared((qg, H), "float32") for _ in range(nacc)]
                accs = [T.alloc_l0c((qg * H, blk), "float32") for _ in range(nacc)]
                lgs = [T.alloc_shared((qg * H, half), "float32") for _ in range(nacc)]
                obs = [T.alloc_shared((qg * half,), "float32") for _ in range(nacc)]

                T.copy(k[kt * blk, 0], k_l1)
                for gp in T.Pipelined(gpc // nacc, num_stages=stages):
                    for off in tuple(range(nacc)):
                        acc, lg, ob, qb, wb = accs[off], lgs[off], obs[off], q_l1[off], w_s[off]
                        g = mc * gpc + gp * nacc + off
                        im0 = g * qg
                        T.copy(q[im0 * H, 0], qb)
                        T.copy(w[im0, 0], wb)
                        T.gemm(qb, k_l1, acc, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc, lg)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for qi in T.unroll(qg):
                                accv = T.simd.alloc_local((nchunk,), "float32")
                                for c in T.unroll(nchunk):
                                    accv[c] = T.simd.vdup(0.0, "float32", full)
                                for j in T.serial(H):
                                    for c in T.unroll(nchunk):
                                        xr = T.simd.vld(lg[qi * H + j, c * 64])
                                        if mode == "vec2":
                                            accv[c] = T.simd.vadd(accv[c], T.simd.vrelu(xr, full), full)
                                        else:
                                            accv[c] = T.simd.vadd(
                                                accv[c],
                                                T.simd.vmuls(T.simd.vrelu(xr, full), wb[qi, j], full),
                                                full,
                                            )
                                for c in T.unroll(nchunk):
                                    T.simd.vsts(ob[qi * half + c * 64], accv[c], full)
                        for qi in T.unroll(qg):
                            base = (im0 + qi) * n + kt * blk
                            T.dual_copy(ob[qi * half : (qi + 1) * half], o[base : base + blk])

    return main


def bench(fn, warmup=5, rep=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


def run(mode, stages, mchunks, qg, blk, nacc):
    q = torch.randn(M * H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(N, D, dtype=torch.bfloat16).npu()
    w = torch.rand(M, H, dtype=torch.float32).npu()
    o = torch.empty((M * N,), dtype=torch.float32).npu()
    fn = _k(mode, stages, mchunks, qg, blk, nacc)
    fn(q, k, w, o)
    torch.npu.synchronize()
    return bench(lambda: fn(q, k, w, o))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    st = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    for s in (sys.argv[3] if len(sys.argv) > 3 else "2:512:16:2,2:256:16:4").split(","):
        qg, blk, mc, nacc = [int(x) for x in s.split(":")]
        try:
            print(f"{mode:5s} qg{qg} blk{blk} mc{mc} nacc{nacc} st{st} us {run(mode, st, mc, qg, blk, nacc):.1f}", flush=True)
        except Exception as e:
            print(f"{mode:5s} qg{qg} blk{blk} mc{mc} nacc{nacc} st{st} ERR {str(e)[:100]}", flush=True)
