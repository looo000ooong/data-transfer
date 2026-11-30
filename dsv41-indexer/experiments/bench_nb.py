import sys, time, torch, torch_npu
sys.path.insert(0, "/tmp/p12")
import topk_clean as tc
def bench(fn, iters=20, warm=5):
    for _ in range(warm): fn()
    torch.npu.synchronize()
    t0=time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter()-t0)/iters*1e6
m,n,k=1024,16384,512
logits = torch.randn(m,n).abs().npu()
for nb in [28,56,112]:
    ker = tc._topk_kernel(m,n,k,nb,tc.CAP)
    oi=torch.empty((m,k),dtype=torch.int32,device=logits.device)
    ov=torch.empty((m,k),dtype=torch.float32,device=logits.device)
    def run(): ker(logits, oi, ov)
    run(); torch.npu.synchronize()
    t=bench(run)
    print(f"num_blocks {nb}: {t:.1f}us")
t=bench(lambda: torch.topk(logits,k,dim=1))
print(f"torch.topk: {t:.1f}us")
