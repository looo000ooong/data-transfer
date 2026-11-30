import sys, time, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from indexer_fwd_v41 import indexer_fwd_v41, indexer_fwd_v41_topk
from reference import ref_score, fp4_fake_quant
def bench(fn,warmup=5,rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
CASES=[("dec-512",1,512),("dec-64k",1,65536),("pre-16-4k",16,4096),("pre-128-8k",128,8192),
       ("pre-512-16k",512,16384),("pre-1024-16k",1024,16384)]
print("case idx_ok val_err score_us full_us topk_us")
for name,m,n in CASES:
    torch.manual_seed(0)
    q=fp4_fake_quant(torch.randn(m,32,128,dtype=torch.bfloat16)).npu()
    k=fp4_fake_quant(torch.randn(n,128,dtype=torch.bfloat16)).npu()
    w=torch.rand(m,32).float().npu()
    cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    idx,val=indexer_fwd_v41_topk(q,k,w,cl,512)
    ref=ref_score(q,k,w,cl)
    rv,ri=torch.topk(ref,512,dim=-1)
    torch.npu.synchronize()
    idx_ok=bool((idx.cpu()==ri.cpu()).all())
    verr=(val.cpu()-rv.cpu()).abs().max().item()
    ts=bench(lambda: indexer_fwd_v41(q,k,w,cl))
    tf=bench(lambda: indexer_fwd_v41_topk(q,k,w,cl,512))
    print(f"{name} {idx_ok} {verr:.2e} {ts:.1f} {tf:.1f} {tf-ts:.1f}")
