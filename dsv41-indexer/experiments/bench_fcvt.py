import sys, time, torch, torch_npu
sys.path.insert(0,"/tmp/p12")
from topk_fcvt import topk_tl
def bench(fn,warmup=5,rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
ev=torch.topk(torch.randn(1024,16384).abs().npu(),512,dim=1)[0].cpu()
x=torch.randn(1024,16384).abs().npu()
iv,vv=topk_tl(x,512); torch.npu.synchronize()
print("set_ok", torch.equal(torch.sort(vv.cpu(),1,descending=True)[0], ev))
print("us", round(bench(lambda: topk_tl(x,512)),1), flush=True)
