import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from reference import fp4_fake_quant

H, D, NUM_BLOCKS = 32, 128, 32

@tilelang.jit(target="ascend")
def score(blk_n=128, epi_heads=H, do_gemm=True):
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
                acc = T.alloc_l0c((blk_n, H), "float32")
                logits_ub = T.alloc_shared((blk_n // 2, H), "float32")
                w_ub = T.alloc_shared((H,), "float32")
                out_ub = T.alloc_shared((blk_n // 2,), "float32")
                T.copy(k[i1n * blk_n, 0], k_l1)
                T.copy(q[im, 0, 0], q_l1)
                T.copy(w[im, 0], w_ub)
                if do_gemm:
                    T.gemm(k_l1, q_l1, acc, transpose_B=True, clear_accum=True)
                T.dual_copy(acc, logits_ub)
                with T.SimtVF(threads=blk_n // 2):
                    for i in T.Parallel(blk_n // 2):
                        out_ub[i] = 0.0
                        for j in T.serial(epi_heads):
                            out_ub[i] += T.max(logits_ub[i, j], 0) * w_ub[j]
                base = im * n + i1n * blk_n
                T.dual_copy(out_ub, o[base : base + blk_n])
    return main

def run(blk_n, epi=H, gemm=True):
    def f(q, k, w):
        m = q.shape[0]; n = k.shape[0]
        o = torch.empty((m, n), device=q.device, dtype=torch.float32)
        score(blk_n, epi, gemm)(q.contiguous(), k.contiguous(), w.contiguous(), o.reshape(-1))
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
            t=bench(lambda: run(bn)(q,k,w))
            print(f"  blk_n={bn}: {t:.1f} us")
        t=bench(lambda: run(128, epi=1)(q,k,w))
        print(f"  blk_n=128 epi_heads=1: {t:.1f} us")
        t=bench(lambda: run(128, gemm=False)(q,k,w))
        print(f"  blk_n=128 no_gemm: {t:.1f} us")
