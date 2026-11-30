import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from reference import fp4_fake_quant

H, D, NUM_BLOCKS = 32, 128, 32

@tilelang.jit(target="ascend")
def score_ns(blk_n=128):
    m = T.symbolic("m"); n = T.symbolic("n")
    @T.prim_func
    def main(q: T.Tensor((m, H, D), "bfloat16"),
             k: T.Tensor((n, D), "bfloat16"),
             w: T.Tensor((m, H), "float32"),
             o: T.Tensor((m * n,), "float32")):
        nt = n // blk_n
        with T.Kernel(NUM_BLOCKS) as bx:
            for tile in T.Persistent([m * nt], NUM_BLOCKS, bx):
                im = tile // nt; i1n = tile % nt
                k_l1 = T.alloc_l1((blk_n, D), "bfloat16")
                q_l1 = T.alloc_l1((H, D), "bfloat16")
                acc = T.alloc_l0c((H, blk_n), "float32")
                logits_ub = T.alloc_shared((H, blk_n // 2), "float32")
                w_ub = T.alloc_shared((H,), "float32")
                out_ub = T.alloc_shared((blk_n // 2,), "float32")
                T.copy(k[i1n * blk_n, 0], k_l1)
                T.copy(q[im, 0, 0], q_l1)
                T.copy(w[im, 0], w_ub)
                T.gemm(q_l1, k_l1, acc, transpose_B=True, clear_accum=True)
                T.dual_copy(acc, logits_ub)
                with T.SimtVF(threads=blk_n // 2):
                    for i in T.Parallel(blk_n // 2):
                        out_ub[i] = 0.0
                        for j in T.serial(H):
                            out_ub[i] += T.max(logits_ub[j, i], 0) * w_ub[j]
                base = im * n + i1n * blk_n
                T.dual_copy(out_ub, o[base : base + blk_n])
    return main

def run(bn):
    def f(q, k, w):
        m = q.shape[0]; n = k.shape[0]
        o = torch.empty((m, n), device=q.device, dtype=torch.float32)
        score_ns(bn)(q.contiguous(), k.contiguous(), w.contiguous(), o.reshape(-1))
        return o
    return f

def bench(fn, warmup=3, rep=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]

if __name__ == "__main__":
    for (m,n) in [(128,4096),(512,16384)]:
        torch.manual_seed(0)
        q=fp4_fake_quant(torch.randn(m,H,D,device="npu",dtype=torch.bfloat16))
        k=fp4_fake_quant(torch.randn(n,D,device="npu",dtype=torch.bfloat16))
        w=torch.rand(m,H,device="npu",dtype=torch.float32)
        print(f"== m={m} n={n}")
        for bn in (128,256,512):
            try:
                t=bench(lambda: run(bn)(q,k,w)); print(f"  N-split blk_n={bn}: {t:.1f} us")
            except Exception as e:
                print(f"  N-split blk_n={bn}: FAIL {type(e).__name__}: {str(e)[:160]}")
