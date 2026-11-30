import sys, time, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p9-develop")
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from variant_c14 import indexer_c14
from variant_c14m1792 import indexer_c14m1792
from variant_c14m3584 import indexer_c14m3584
from variant_c14m896 import indexer_c14m896
from reference import ref_score, fp4_fake_quant
def bench(fn,warmup=5,rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
for m,n in [(512,16384),(1024,16384)]:
    torch.manual_seed(0)
    q=fp4_fake_quant(torch.randn(m,32,128,dtype=torch.bfloat16)).npu()
    k=fp4_fake_quant(torch.randn(n,128,dtype=torch.bfloat16)).npu()
    w=torch.rand(m,32).float().npu()
    cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    ref=ref_score(q,k,w,cl)
    r=[]
    for tag,fn in [("1792",indexer_c14m1792),("3584",indexer_c14m3584),("896",indexer_c14m896)]:
        e=(fn(q,k,w,cl)-ref).abs().max().item()
        r.append(f"{tag}:{bench(lambda: fn(q,k,w,cl)):.1f}(e{e:.0e})")
    print(f"m={m} n={n} " + " ".join(r))
