import sys, time, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p12-develop")
from topk_clean import topk_tl
def bench(fn,warmup=5,rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
CASES=[("pre-1024-16k",1024,16384),("pre-512-16k",512,16384),("pre-128-8k",128,8192),("dec-64k",1,65536),("pre-16-4k",16,4096)]
print("case m n topk_us floor_us ratio")
for name,m,n in CASES:
    torch.manual_seed(0)
    x=torch.randn(m,n,device="npu")
    t=bench(lambda: topk_tl(x,512))
    floor=m*n*4/1.47e12*1e6
    print(f"{name} {m} {n} {t:.1f} {floor:.1f} {t/floor:.1f}x", flush=True)
