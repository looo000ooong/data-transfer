import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from reference import fp4_fake_quant
H,D,NB=32,128,32

@tilelang.jit(target="ascend")
def score(block_q=16, blk_n=128, epi=H, gemm=True):
    m=T.symbolic("m"); n=T.symbolic("n"); QH=block_q*H
    @T.prim_func
    def main(q: T.Tensor((m*H,D),"bfloat16"), k: T.Tensor((n,D),"bfloat16"),
             w: T.Tensor((m*H,),"float32"), o: T.Tensor((m,n),"float32")):
        nq=m//block_q; nt=n//blk_n
        with T.Kernel(NB) as bx:
            for tile in T.Persistent([nq*nt], NB, bx):
                iq=tile//nt; i1n=tile%nt
                q_l1=T.alloc_l1((QH,D),"bfloat16"); k_l1=T.alloc_l1((blk_n,D),"bfloat16")
                acc=T.alloc_l0c((QH,blk_n),"float32")
                log_ub=T.alloc_shared((QH,blk_n//2),"float32")
                w_ub=T.alloc_shared((QH,),"float32")
                out_ub=T.alloc_shared((block_q,blk_n//2),"float32")
                T.copy(q[iq*QH,0],q_l1); T.copy(k[i1n*blk_n,0],k_l1); T.copy(w[iq*QH],w_ub)
                if gemm: T.gemm(q_l1,k_l1,acc,transpose_B=True,clear_accum=True)
                T.dual_copy(acc,log_ub)
                with T.SimtVF(threads=256):
                    for i,j in T.Parallel(block_q,blk_n//2):
                        out_ub[i,j]=0.0
                        for hh in T.serial(epi):
                            out_ub[i,j]+=T.max(log_ub[i*H+hh,j],0)*w_ub[i*H+hh]
                T.dual_copy(out_ub,o[iq*block_q:(iq+1)*block_q,i1n*blk_n:(i1n+1)*blk_n])
    return main

def run(bq,bn,epi=H,gemm=True):
    def f(q,k,w):
        m=q.shape[0]; n=k.shape[0]
        o=torch.empty((m,n),device=q.device,dtype=torch.float32)
        score(bq,bn,epi,gemm)(q.reshape(-1,D).contiguous(),k.contiguous(),w.reshape(-1).contiguous(),o)
        return o
    return f
def bench(fn,warmup=3,rep=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
m,n=512,16384
torch.manual_seed(0)
q=fp4_fake_quant(torch.randn(m,H,D,device="npu",dtype=torch.bfloat16))
k=fp4_fake_quant(torch.randn(n,D,device="npu",dtype=torch.bfloat16))
w=torch.rand(m,H,device="npu",dtype=torch.float32)
for (bq,bn,epi,gemm) in [(16,128,H,True),(8,256,H,True),(16,128,1,True),(16,128,H,False)]:
    try:
        t=bench(lambda: run(bq,bn,epi,gemm)(q,k,w)); print(f"bq={bq} bn={bn} epi={epi} gemm={gemm}: {t:.1f}us")
    except Exception as e:
        print(f"bq={bq} bn={bn} epi={epi} gemm={gemm}: FAIL {str(e)[:120]}")
