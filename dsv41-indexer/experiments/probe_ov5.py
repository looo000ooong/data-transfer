"""Cube tile shape sweep with q double-buffering.

qg=2,blk=512 -> M=64,N=512   (current)
qg=4,blk=256 -> M=128,N=256  (CANN-like M=128)
qg=4,blk=512 -> M=128,N=512  (acc 256KB, no ping-pong: expect fail/slow)
"""
import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T

M, N, H, D = 1024, 16384, 32, 128
NB = 28


@tilelang.jit(target="ascend")
def _k(mode: str, stages: int, mchunks: int, qg: int, blk: int, nb: int = NB):
    half = blk // 2
    nchunk = half // 64
    nt = N // blk
    ngroups = M // qg
    gpc = ngroups // mchunks
    assert gpc * mchunks == ngroups and gpc % 2 == 0, (gpc, mchunks, qg, blk)
    assert qg * H * blk * 4 <= 256 * 1024, "L0C overflow"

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
                k_l1 = T.alloc_l1((blk, D), "bfloat16")
                q_l1a = T.alloc_l1((qg * H, D), "bfloat16")
                q_l1b = T.alloc_l1((qg * H, D), "bfloat16")
                w_a = T.alloc_shared((qg, H), "float32")
                w_b = T.alloc_shared((qg, H), "float32")
                acc0 = T.alloc_l0c((qg * H, blk), "float32")
                acc1 = T.alloc_l0c((qg * H, blk), "float32")
                lg0 = T.alloc_shared((qg * H, half), "float32")
                lg1 = T.alloc_shared((qg * H, half), "float32")
                ob0 = T.alloc_shared((qg * half,), "float32")
                ob1 = T.alloc_shared((qg * half,), "float32")

                T.copy(k[kt * blk, 0], k_l1)
                for gp in T.Pipelined(gpc // 2, num_stages=stages):
                    for acc, lg, ob, off, qb, wb in (
                        (acc0, lg0, ob0, 0, q_l1a, w_a),
                        (acc1, lg1, ob1, 1, q_l1b, w_b),
                    ):
                        g = mc * gpc + gp * 2 + off
                        im0 = g * qg
                        T.copy(q[im0 * H, 0], qb)
                        T.copy(w[im0, 0], wb)
                        T.gemm(qb, k_l1, acc, transpose_B=True, clear_accum=True)
                        if mode == "cubeonly":
                            continue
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
                                            T.simd.vmuls(T.simd.vrelu(xr, full), wb[qi, j], full),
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


def run(mode, stages, mchunks, qg, blk):
    q = torch.randn(M * H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(N, D, dtype=torch.bfloat16).npu()
    w = torch.rand(M, H, dtype=torch.float32).npu()
    o = torch.empty((M * N,), dtype=torch.float32).npu()
    fn = _k(mode, stages, mchunks, qg, blk)
    fn(q, k, w, o)
    torch.npu.synchronize()
    return bench(lambda: fn(q, k, w, o))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "cubeonly"
    shapes = sys.argv[2] if len(sys.argv) > 2 else "2:512:16,4:256:16,4:512:8"
    st = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    for s in shapes.split(","):
        qg, blk, mc = [int(x) for x in s.split(":")]
        try:
            print(f"{mode:9s} qg{qg} blk{blk} mc{mc} st{st} us {run(mode, st, mc, qg, blk):.1f}", flush=True)
        except Exception as e:
            print(f"{mode:9s} qg{qg} blk{blk} mc{mc} st{st} ERR {str(e)[:100]}", flush=True)
