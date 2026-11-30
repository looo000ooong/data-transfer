import sys, time, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0, "/tmp/p12")
from reference import fp4_fake_quant
import fused_pipe3 as fused
H,D,TOPK=32,128,512

def bench(fn, warmup=5, rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]

def ref(q,k,w):
    s=torch.einsum('mhd,nd->mhn', q.float(), k.float())
    return (torch.relu(s)*w[:,:,None]).sum(1)

for m,n in [(64,2048),(1024,16384),(512,16384)]:
    torch.manual_seed(0)
    q=fp4_fake_quant(torch.randn(m,H,D,dtype=torch.bfloat16)).npu()
    k=fp4_fake_quant(torch.randn(n,D,dtype=torch.bfloat16)).npu()
    w=torch.rand(m,H).float().npu()
    cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    idx,val=fused.fused_fwd_topk(q,k,w,cl,TOPK); torch.npu.synchronize()
    sc=ref(q,k,w); r=torch.topk(sc,TOPK,dim=1).values
    g=torch.sort(val,dim=1,descending=True).values
    md=(r-g).abs().max().item()
    gather=torch.gather(sc,1,idx.long())
    gd=(torch.sort(gather,dim=1,descending=True).values-r).abs().max().item()
    asc=bool(torch.all(idx[:,1:]>=idx[:,:-1]))
    t=bench(lambda: fused.fused_fwd_topk(q,k,w,cl,TOPK))
    print(f"{m}x{n} us {t:.1f} vdiff {md:.2e} gdiff {gd:.2e} asc {asc}",flush=True)
