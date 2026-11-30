import sys, time, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from reference import fp4_fake_quant
import indexer_fwd_v41 as K
from indexer_fwd_v41 import _score_kernel_big, _mask_kernel, H, D, QG, NUM_BLOCKS

def bench(fn, warmup=5, rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]

def ref(q,k,w):
    # q [m,h,d], k [n,d] -> m,n
    qf=q.float(); kf=k.float()
    s=torch.einsum('mhd,nd->mhn', qf, kf)   # m,h,n
    return (torch.relu(s)*w[:,:,None]).sum(1)

for blk in [512,256,128]:
  for m,n in [(1024,16384),(512,16384)]:
    torch.manual_seed(0)
    q=fp4_fake_quant(torch.randn(m,H,D,dtype=torch.bfloat16)).npu()
    k=fp4_fake_quant(torch.randn(n,D,dtype=torch.bfloat16)).npu()
    w=torch.rand(m,H).float().npu()
    logits=torch.empty((m,n),device="npu",dtype=torch.float32)
    ngroups=m//QG
    want=max(1,(896 if m>=512 else 224)//(n//blk))
    cap=max(1,ngroups//2); mchunks=1
    while mchunks*2<=min(cap,want): mchunks*=2
    if ngroups%mchunks: 
        print(blk,m,"skip mchunks",mchunks); continue
    gpc=ngroups//mchunks
    try:
        fn=_score_kernel_big(H,D,blk,NUM_BLOCKS,mchunks,gpc,QG)
        fn(q.reshape(m*H,D).contiguous(),k.contiguous(),w.contiguous(),logits.reshape(-1))
        torch.npu.synchronize()
        md=(logits-ref(q,k,w)).abs().max().item()
        t=bench(lambda: fn(q.reshape(m*H,D).contiguous(),k.contiguous(),w.contiguous(),logits.reshape(-1)))
        print(f"blk{blk} {m}x{n} us {t:.1f} maxdiff {md:.2e}",flush=True)
    except Exception as e:
        print(f"blk{blk} {m}x{n} ERR {type(e).__name__}: {str(e)[:200]}",flush=True)
