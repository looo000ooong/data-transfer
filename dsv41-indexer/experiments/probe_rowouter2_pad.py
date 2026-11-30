"""Row-outer score with variable blk_n and padded lg row stride.

Goal: blk_n=256 gives fixpipe 246us (8.5 TB/s) vs blk512 383us, but the SIMD
epilogue at a 512B lg row stride is 1.8x slower. Pad lg's row to 256 floats
(1KB) while writing only `half` columns -> keep the fast fixpipe AND the fast
epilogue.

configs: blk:pad
  512:256  <- control (no pad needed)
  256:256  <- target (fixpipe 246 + 1KB epilogue stride)
  256:128  <- control (512B stride, epilogue penalty)
"""
import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T

M, N, H, D = 1024, 16384, 32, 128
NB = 28
QG = 2
GPT = 2
VL = 64


@tilelang.jit(target="ascend")
def _k(blk: int, pad: int, stages: int, nb: int = NB):
    half = blk // 2
    nchunk = half // VL
    nt = N // blk
    rows_per_tile = QG * GPT
    nrt = M // rows_per_tile
    assert pad >= half

    @T.prim_func
    def main(
        q: T.Tensor((M * H, D), "bfloat16"),
        k: T.Tensor((N, D), "bfloat16"),
        w: T.Tensor((M, H), "float32"),
        o: T.Tensor((M, N), "float32"),
    ):
        with T.Kernel(nb) as bx:
            for g in T.Persistent([nrt], nb, bx):
                im0 = g * rows_per_tile
                q_l1a = T.alloc_l1((QG * H, D), "bfloat16")
                q_l1b = T.alloc_l1((QG * H, D), "bfloat16")
                w_a = T.alloc_shared((QG, H), "float32")
                w_b = T.alloc_shared((QG, H), "float32")
                acc0 = T.alloc_l0c((QG * H, blk), "float32")
                acc1 = T.alloc_l0c((QG * H, blk), "float32")
                lg0 = T.alloc_shared((QG * H, pad), "float32")
                lg1 = T.alloc_shared((QG * H, pad), "float32")
                ob0 = T.alloc_shared((QG, half), "float32")
                ob1 = T.alloc_shared((QG, half), "float32")
                T.copy(q[im0 * H, 0], q_l1a)
                T.copy(q[(im0 + QG) * H, 0], q_l1b)
                T.copy(w[im0, 0], w_a)
                T.copy(w[im0 + QG, 0], w_b)
                for kt in T.Pipelined(nt, num_stages=stages):
                    k_l1 = T.alloc_l1((blk, D), "bfloat16")
                    T.copy(k[kt * blk, 0], k_l1)
                    for acc, lg, ob, qb, wb, roff in (
                        (acc0, lg0, ob0, q_l1a, w_a, 0),
                        (acc1, lg1, ob1, q_l1b, w_b, QG),
                    ):
                        T.gemm(qb, k_l1, acc, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc, lg[:, 0:half])
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for qi in T.unroll(QG):
                                accv = T.simd.alloc_local((nchunk,), "float32")
                                for c in T.unroll(nchunk):
                                    accv[c] = T.simd.vdup(0.0, "float32", full)
                                for j in T.serial(H):
                                    for c in T.unroll(nchunk):
                                        xr = T.simd.vld(lg[qi * H + j, c * VL])
                                        accv[c] = T.simd.vadd(
                                            accv[c],
                                            T.simd.vmuls(T.simd.vrelu(xr, full), wb[qi, j], full),
                                            full,
                                        )
                                for c in T.unroll(nchunk):
                                    T.simd.vsts(ob[qi, c * VL], accv[c], full)
                        for qi in T.unroll(QG):
                            row = im0 + roff + qi
                            T.dual_copy(ob[qi:qi + 1, 0:half],
                                        o[row:row + 1, kt * blk:kt * blk + blk])

    return main


def bench(fn, warmup=5, rep=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


def run(blk, pad, stages):
    q = torch.randn(M * H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(N, D, dtype=torch.bfloat16).npu()
    w = torch.rand(M, H, dtype=torch.float32).npu()
    o = torch.empty((M, N), dtype=torch.float32).npu()
    fn = _k(blk, pad, stages)
    fn(q, k, w, o)
    torch.npu.synchronize()
    return bench(lambda: fn(q, k, w, o))


if __name__ == "__main__":
    st = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    for s in (sys.argv[2] if len(sys.argv) > 2 else "512:256,256:256,256:128").split(","):
        blk, pad = [int(x) for x in s.split(":")]
        try:
            print(f"rowpad blk{blk} pad{pad} st{st} us {run(blk, pad, st):.1f}", flush=True)
        except Exception as e:
            print(f"rowpad blk{blk} pad{pad} st{st} ERR {str(e)[:110]}", flush=True)
