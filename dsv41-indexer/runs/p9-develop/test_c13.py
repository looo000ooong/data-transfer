import sys, time, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p9-develop")
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from variant_c13 import indexer_c13
from reference import ref_score, fp4_fake_quant
def bench(fn,warmup=5,rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
for m,n in [(16,2048),(128,4096),(512,16384),(1024,16384)]:
    torch.manual_seed(0)
    q=fp4_fake_quant(torch.randn(m,32,128,dtype=torch.bfloat16)).npu()
    k=fp4_fake_quant(torch.randn(n,128,dtype=torch.bfloat16)).npu()
    w=torch.rand(m,32).float().npu()
    cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    out=indexer_c13(q,k,w,cl); ref=ref_score(q,k,w,cl); torch.npu.synchronize()
    print(f"m={m} n={n} err={(out-ref).abs().max().item():.2e} t={bench(lambda: indexer_c13(q,k,w,cl)):.1f}")
