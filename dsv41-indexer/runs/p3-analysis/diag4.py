import sys, time, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p3-analysis")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from diag3 import run
from reference import fp4_fake_quant
H,D=32,128
CASES=[("dec-512",1,512),("dec-4k",1,4096),("dec-16k",1,16384),("dec-64k",1,65536),
       ("pre-16-4k",16,4096),("pre-128-4k",128,4096),("pre-128-8k",128,8192),
       ("pre-512-16k",512,16384),("pre-1024-16k",1024,16384)]
def bench(fn,warmup=3,rep=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
print("case m n bn256 bn512")
for name,m,n in CASES:
    torch.manual_seed(0)
    q=fp4_fake_quant(torch.randn(m,H,D,device="npu",dtype=torch.bfloat16))
    k=fp4_fake_quant(torch.randn(n,D,device="npu",dtype=torch.bfloat16))
    w=torch.rand(m,H,device="npu",dtype=torch.float32)
    t256=bench(lambda: run(256)(q,k,w)); t512=bench(lambda: run(512)(q,k,w))
    print(f"{name} {m} {n} {t256:.1f} {t512:.1f}")
