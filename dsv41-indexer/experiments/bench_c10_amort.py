import sys, time, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from indexer_fwd_v41 import indexer_fwd_v41_topk
from reference import fp4_fake_quant
H,D,TOPK=32,128,512
CASES=[("dec-512",1,512),("dec-16k",1,16384),("dec-64k",1,65536),
       ("pre-16-4k",16,4096),("pre-128-8k",128,8192),
       ("pre-512-16k",512,16384),("pre-1024-16k",1024,16384)]
def bench_amort(fn,warm=5,rep=30):
    for _ in range(warm): fn()
    torch.npu.synchronize(); t0=time.perf_counter()
    for _ in range(rep): fn()
    torch.npu.synchronize(); return (time.perf_counter()-t0)/rep*1e6
print("case m n c10_e2e_amort_us")
for name,m,n in CASES:
    torch.manual_seed(0)
    q=torch.randn(1,m,H,D,device="npu",dtype=torch.bfloat16)
    k=torch.randn(1,n,1,D,device="npu",dtype=torch.bfloat16)
    w=torch.rand(1,m,H,device="npu",dtype=torch.float32)
    qq=fp4_fake_quant(q[0]); kk=fp4_fake_quant(k[0,:,0,:]); ww=w[0]
    cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    fn=lambda: indexer_fwd_v41_topk(qq,kk,ww,cl,topk=TOPK)
    fn(); torch.npu.synchronize()
    t=bench_amort(fn)
    print(f"{name} {m} {n} {t:.1f}", flush=True)
