import sys, time, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0,"/tmp/p12")
from reference import fp4_fake_quant
import fused_notopk as F
def bench(fn,warmup=5,rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
H,D,TOPK=32,128,512
for m,n in [(1024,16384)]:
    torch.manual_seed(0)
    q=fp4_fake_quant(torch.randn(m,H,D,dtype=torch.bfloat16)).npu()
    k=fp4_fake_quant(torch.randn(n,D,dtype=torch.bfloat16)).npu()
    w=torch.rand(m,H).float().npu(); cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    F.fused_fwd_topk(q,k,w,cl,TOPK); torch.npu.synchronize()
    print("notopk", round(bench(lambda: F.fused_fwd_topk(q,k,w,cl,TOPK)),1),flush=True)
