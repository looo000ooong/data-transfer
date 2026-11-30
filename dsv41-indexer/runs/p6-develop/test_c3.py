import sys, time, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p6-develop")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from variant_c3 import indexer_c3
from reference import v41_indexer_score, fp4_fake_quant
H,D=32,128
def bench(fn,warmup=3,rep=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
for (m,n,bq,bn) in [(16,4096,16,128),(128,4096,16,128),(512,16384,16,128),(1024,16384,16,128),(1,4096,1,128)]:
    torch.manual_seed(0)
    q=fp4_fake_quant(torch.randn(m,H,D,device="npu",dtype=torch.bfloat16))
    k=fp4_fake_quant(torch.randn(n,D,device="npu",dtype=torch.bfloat16))
    w=torch.rand(m,H,device="npu",dtype=torch.float32)
    cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    out=indexer_c3(q,k,w,bq,bn)
    ref=v41_indexer_score(q,k,w,cl)
    torch.npu.synchronize()
    err=(out-ref).abs().max().item()
    t=bench(lambda: indexer_c3(q,k,w,bq,bn))
    print(f"m={m} n={n} bq={bq} bn={bn} err={err:.2e} t={t:.1f}us")
