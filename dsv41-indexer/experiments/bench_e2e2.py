import sys, time, torch, torch_npu, importlib
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0, "/tmp/p12")
from reference import fp4_fake_quant
mod = importlib.import_module(sys.argv[1] if len(sys.argv)>1 else "indexer_rowub")
import cann_ops_transformer as c
H, D, TOPK = 32, 128, 512

def bench(fn, warmup=5, rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]

def ref_idx(q,k,w,cl):
    s=torch.einsum('mhd,nd->mhn', q.float(), k.float())
    sc=(torch.relu(s)*w[:,:,None]).sum(1)
    # mask
    j=torch.arange(sc.shape[1],device=sc.device)
    sc=torch.where(j[None,:]<cl[:,None], sc, torch.full_like(sc,-float('inf')))
    return torch.topk(sc, TOPK, dim=1).values

for m,n in [(1024,16384),(512,16384)]:
    torch.manual_seed(0)
    q=fp4_fake_quant(torch.randn(m,H,D,dtype=torch.bfloat16)).npu()
    k=fp4_fake_quant(torch.randn(n,D,dtype=torch.bfloat16)).npu()
    w=torch.rand(m,H).float().npu()
    cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    idx,val=mod.indexer_fwd_v41_topk(q,k,w,cl,TOPK); torch.npu.synchronize()
    r=ref_idx(q,k,w,cl); g=torch.sort(val,dim=1,descending=True).values
    md=(r-g).abs().max().item()
    t=bench(lambda: mod.indexer_fwd_v41_topk(q,k,w,cl,TOPK))
    print(f"{m}x{n} e2e {t:.1f} maxdiff {md:.2e}",flush=True)
