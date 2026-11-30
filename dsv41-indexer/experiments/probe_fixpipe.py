"""Fixpipe microbenchmark: gemm + dual_copy only (no topk), varying blk_n.

Measures the L0C->UB fixpipe floor in isolation. The epilogue is replaced by a
trivial consume (read one lane of lg -> GM scalar) so lg is not dead-code
eliminated, but vector work is negligible -> the wall reflects gemm + fixpipe.
"""
import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T

M, N, H, D = 1024, 16384, 32, 128
NB = 28
QG = 2
GPT = 2


@tilelang.jit(target="ascend")
def _k(blk: int, stages: int, nb: int = NB):
    half = blk // 2
    nt = N // blk
    rows_per_tile = QG * GPT
    nrt = M // rows_per_tile

    @T.prim_func
    def main(
        q: T.Tensor((M * H, D), "bfloat16"),
        k: T.Tensor((N, D), "bfloat16"),
        out: T.Tensor((M,), "float32"),
    ):
        with T.Kernel(nb) as bx:
            for g in T.Persistent([nrt], nb, bx):
                im0 = g * rows_per_tile
                q_l1a = T.alloc_l1((QG * H, D), "bfloat16")
                q_l1b = T.alloc_l1((QG * H, D), "bfloat16")
                acc0 = T.alloc_l0c((QG * H, blk), "float32")
                acc1 = T.alloc_l0c((QG * H, blk), "float32")
                lg0 = T.alloc_shared((QG * H, half), "float32")
                lg1 = T.alloc_shared((QG * H, half), "float32")
                ob0 = T.alloc_shared((QG,), "float32")
                ob1 = T.alloc_shared((QG,), "float32")
                T.copy(q[im0 * H, 0], q_l1a)
                T.copy(q[(im0 + QG) * H, 0], q_l1b)
                for kt in T.Pipelined(nt, num_stages=stages):
                    k_l1 = T.alloc_l1((blk, D), "bfloat16")
                    T.copy(k[kt * blk, 0], k_l1)
                    for acc, lg, ob, qb, roff in (
                        (acc0, lg0, ob0, q_l1a, 0),
                        (acc1, lg1, ob1, q_l1b, QG),
                    ):
                        T.gemm(qb, k_l1, acc, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc, lg)
                        with T.SimdVF():
                            for qi in T.unroll(QG):
                                v = T.simd.vld(lg[qi * H, 0])
                                T.simd.vsts(ob[qi], v, dist="ONEPT_B32", extent=1)
                T.copy(ob0, out[im0:im0 + QG])
                T.copy(ob1, out[im0 + QG:im0 + 2 * QG])

    return main


def bench(fn, warmup=5, rep=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


def run(blk, stages):
    q = torch.randn(M * H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(N, D, dtype=torch.bfloat16).npu()
    out = torch.empty((M,), dtype=torch.float32).npu()
    fn = _k(blk, stages)
    fn(q, k, out)
    torch.npu.synchronize()
    return bench(lambda: fn(q, k, out))


if __name__ == "__main__":
    for s in (sys.argv[1] if len(sys.argv) > 1 else "512").split(","):
        blk = int(s)
        try:
            print(f"fixpipe blk{blk} us {run(blk, 2):.1f}", flush=True)
        except Exception as e:
            print(f"fixpipe blk{blk} ERR {str(e)[:110]}", flush=True)
