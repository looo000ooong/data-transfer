import sys, time, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p12-develop")
from topk_clean import topk_tl
def bench(fn,warmup=5,rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
for m,n in [(1024,16384),(512,16384),(128,8192),(16,4096)]:
    torch.manual_seed(0); x=torch.randn(m,n).abs().npu()
    ev=torch.topk(x.cpu(),512,dim=1)[0]
    iv,vv=topk_tl(x,512); torch.npu.synchronize()
    ok=torch.equal(torch.sort(vv.cpu(),1,descending=True)[0],ev)
    print(m,n,"set_ok",ok,"us",round(bench(lambda: topk_tl(x,512)),1),flush=True)
