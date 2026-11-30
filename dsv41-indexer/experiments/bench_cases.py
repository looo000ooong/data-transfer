import sys, time, torch, torch_npu
sys.path.insert(0, "/tmp/p12")
from topk_clean import topk_tl
def bench(fn, iters=20, warm=5):
    for _ in range(warm): fn()
    torch.npu.synchronize()
    t0=time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter()-t0)/iters*1e6
CASES=[("dec-512",1,512),("dec-64k",1,65536),("pre-16-4k",16,4096),("pre-128-8k",128,8192),("pre-512-16k",512,16384),("pre-1024-16k",1024,16384)]
for name,m,n in CASES:
    k=min(512,n)
    logits=torch.randn(m,n).abs().npu()
    idx,val=topk_tl(logits,k); torch.npu.synchronize()
    ev,ei=torch.topk(logits.cpu(),k,dim=1)
    ok=all(set(idx.cpu()[r].tolist())==set(ei[r].tolist()) for r in range(m))
    t_ours=bench(lambda: topk_tl(logits,k))
    t_torch=bench(lambda: torch.topk(logits,k,dim=1))
    print(f"{name:12s} ours {t_ours:8.1f}us torch {t_torch:8.1f}us speedup {t_torch/t_ours:.2f}x exact {ok}")
