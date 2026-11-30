import sys, time, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p8-develop")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from variant_c4 import indexer_c4
from reference import v41_indexer_score
H,D=32,128
def bench(fn,warmup=3,rep=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
for (m,n) in [(16,2048),(128,4096)]:
    torch.manual_seed(0)
    q=torch.randn(m,H,D,device="npu",dtype=torch.bfloat16)
    k=torch.randn(n,D,device="npu",dtype=torch.bfloat16)
    w=torch.rand(m,H,device="npu",dtype=torch.float32)
    cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    out=indexer_c4(q,k,w,cl)
    ref=v41_indexer_score(q,k,w,cl)
    torch.npu.synchronize()
    err=(out-ref).abs().max().item()
    print(f"m={m} n={n} err={err:.3e} t={bench(lambda: indexer_c4(q,k,w,cl)):.1f}us")
