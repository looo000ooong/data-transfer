import sys, time, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
from indexer_fwd_v41 import indexer_fwd_v41
def bench(fn, warmup=5, rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
for m,n in [(1024,16384),(512,16384),(1,65536)]:
    q=torch.randn(m,32,128,device="npu",dtype=torch.bfloat16)
    k=torch.randn(n,128,device="npu",dtype=torch.bfloat16)
    w=torch.rand(m,32,device="npu",dtype=torch.float32)
    cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    full=bench(lambda: indexer_fwd_v41(q,k,w,cl,apply_mask=True))
    score=bench(lambda: indexer_fwd_v41(q,k,w,cl,apply_mask=False))
    print(f"m={m} n={n} score_only={score:.1f}us full={full:.1f}us mask={full-score:.1f}us")
