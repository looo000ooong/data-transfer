import sys, time, torch, torch_npu, importlib
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0, "/tmp/p12")
from reference import fp4_fake_quant
mod = importlib.import_module(sys.argv[1] if len(sys.argv)>1 else "score_fma")

def bench(fn, warmup=5, rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]

def ref(q,k,w):
    s=torch.einsum('mhd,nd->mhn', q.float(), k.float())
    return (torch.relu(s)*w[:,:,None]).sum(1)

for m,n in [(1024,16384),(512,16384)]:
    torch.manual_seed(0)
    q=fp4_fake_quant(torch.randn(m,32,128,dtype=torch.bfloat16)).npu()
    k=fp4_fake_quant(torch.randn(n,128,dtype=torch.bfloat16)).npu()
    w=torch.rand(m,32).float().npu()
    cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    o=mod.indexer_fwd_v41(q,k,w,cl); torch.npu.synchronize()
    md=(o-ref(q,k,w)).abs().max().item()
    t=bench(lambda: mod.indexer_fwd_v41(q,k,w,cl))
    print(f"{m}x{n} us {t:.1f} maxdiff {md:.2e}",flush=True)
