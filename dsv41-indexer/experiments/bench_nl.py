import sys, time, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p12-develop")
import topk_clean as tc
def bench(fn,warmup=5,rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
m,n,k=1024,16384,512
x=torch.randn(m,n).abs().npu()
for nl in [0,1,2,3]:
    oi=torch.empty((m,k),device="npu",dtype=torch.int32); ov=torch.empty((m,k),device="npu",dtype=torch.float32)
    ker=tc._topk_kernel(m,n,k,56,tc.CAP,nl)
    ker(x.contiguous(),oi,ov); torch.npu.synchronize()
    print("nl",nl,"us",round(bench(lambda: ker(x.contiguous(),oi,ov)),1),flush=True)
