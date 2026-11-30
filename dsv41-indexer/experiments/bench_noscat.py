import sys, time, torch, torch_npu
sys.path.insert(0,"/tmp/p12")
from topk_noscat import topk_tl
def bench(fn,warmup=5,rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
for m,n in [(1024,16384),(512,16384)]:
    x=torch.randn(m,n,device="npu"); print(m,n,round(bench(lambda: topk_tl(x,512)),1),flush=True)
