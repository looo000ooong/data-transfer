"""Group-outer score with N accumulators (ping-pong) and variable tile shape.

Goal: test the "group-outer + double accumulator + qg=4" fix for fusion.
L0C budget: qg*H*blk*4*nacc <= 256KB.
  qg2 blk512 nacc2 = 2x128KB  (fits)
  qg4 blk512 nacc1 = 256KB    (single acc, known 644.7)
  qg4 blk256 nacc2 = 2x128KB  (double acc, but 512B lg stride)
  qg2 blk256 nacc2 = 2x64KB   (control for the 512B stride penalty)
"""
import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T

M, N, H, D = 1024, 16384, 32, 128
NB = 28


@tilelang.jit(target="ascend")
def _k(qg: int, blk: int, nacc: int, stages: int, nb: int = NB):
    half = blk // 2
    nchunk = half // 64
    nt = N // blk
    ngroups = M // qg
    assert qg * H * blk * 4 * nacc <= 256 * 1024, "L0C overflow"
    assert nt % nacc == 0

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
                accs = [T.alloc_l0c((qg * H, blk), "float32") for _ in range(nacc)]
                lgs = [T.alloc_shared((qg * H, half), "float32") for _ in range(nacc)]
                obs = [T.alloc_shared((qg * half,), "float32") for _ in range(nacc)]
                T.copy(q[im0 * H, 0], q_l1)
                T.copy(w[im0, 0], w_ub)
                for kt2 in T.Pipelined(nt // nacc, num_stages=stages):
                    for off in tuple(range(nacc)):
                        kt = kt2 * nacc + off
                        acc, lg, ob = accs[off], lgs[off], obs[off]
                        k_l1 = T.alloc_l1((blk, D), "bfloat16")
                        T.copy(k[kt * blk, 0], k_l1)
                        T.gemm(q_l1, k_l1, acc, transpose_B=True, clear_accum=True)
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
                                        accv[c] = T.simd.vadd(
                                            accv[c],
                                            T.simd.vmuls(T.simd.vrelu(xr, full), w_ub[qi, j], full),
                                            full,
                                        )
                                for c in T.unroll(nchunk):
                                    T.simd.vsts(ob[qi * half + c * 64], accv[c], full)
                        for qi in T.unroll(qg):
                            base = (im0 + qi) * N + kt * blk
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


def run(qg, blk, nacc, stages):
    q = torch.randn(M * H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(N, D, dtype=torch.bfloat16).npu()
    w = torch.rand(M, H, dtype=torch.float32).npu()
    o = torch.empty((M * N,), dtype=torch.float32).npu()
    fn = _k(qg, blk, nacc, stages)
    fn(q, k, w, o)
    torch.npu.synchronize()
    return bench(lambda: fn(q, k, w, o))


if __name__ == "__main__":
    st = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    for s in (sys.argv[2] if len(sys.argv) > 2 else "2:512:2,4:512:1,4:256:2,2:256:2").split(","):
        qg, blk, nacc = [int(x) for x in s.split(":")]
        try:
            print(f"gouter qg{qg} blk{blk} nacc{nacc} st{st} us {run(qg, blk, nacc, st):.1f}", flush=True)
        except Exception as e:
            print(f"gouter qg{qg} blk{blk} nacc{nacc} st{st} ERR {str(e)[:110]}", flush=True)
