import sys, time, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p9-develop")
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p8-develop")
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from variant_c17 import indexer_c17 as indexer_c14
from variant_c11 import indexer_c11
from reference import ref_score, fp4_fake_quant
def bench(fn,warmup=5,rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
CASES=[("dec-512",1,512),("dec-4k",1,4096),("dec-16k",1,16384),("dec-32k",1,32768),("dec-64k",1,65536),
       ("pre-16-2k",16,2048),("pre-16-4k",16,4096),("pre-128-4k",128,4096),("pre-128-8k",128,8192),
       ("pre-512-8k",512,8192),("pre-512-16k",512,16384),("pre-1024-16k",1024,16384)]
print("case err fn t_us")
for name,m,n in CASES:
    torch.manual_seed(0)
    q=fp4_fake_quant(torch.randn(m,32,128,dtype=torch.bfloat16)).npu()
    k=fp4_fake_quant(torch.randn(n,128,dtype=torch.bfloat16)).npu()
    w=torch.rand(m,32).float().npu()
    cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    fn = indexer_c11 if m < 2 else indexer_c14
    tag = "c11" if m < 2 else "c14"
    out=fn(q,k,w,cl); ref=ref_score(q,k,w,cl); torch.npu.synchronize()
    print(f"{name} {(out-ref).abs().max().item():.2e} {tag} {bench(lambda: fn(q,k,w,cl)):.1f}")
