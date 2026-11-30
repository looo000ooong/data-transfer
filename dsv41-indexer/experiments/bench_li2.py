import sys, time, torch, torch_npu
import cann_ops_transformer as c
H, D, TOPK = 32, 128, 512
CASES = [
    ("dec-4k",1,4096),("dec-32k",1,32768),("pre-16-2k",16,2048),("pre-128-4k",128,4096),("pre-512-8k",512,8192),
    ("dec-512", 1, 512), ("dec-16k", 1, 16384), ("dec-64k", 1, 65536),
    ("pre-16-4k", 16, 4096), ("pre-128-8k", 128, 8192),
    ("pre-512-16k", 512, 16384), ("pre-1024-16k", 1024, 16384),
]
def call(q,k,w,md,m,n):
    return c.lightning_indexer(q,k,w,TOPK,metadata=md,max_seqlen_q=m,
        layout_q="BSND",layout_k="BSND",mask_mode=0,cmp_ratio=1,return_value=1)
def bench_amort(fn, warm=5, rep=50):
    for _ in range(warm): fn()
    torch.npu.synchronize()
    t0=time.perf_counter()
    for _ in range(rep): fn()
    torch.npu.synchronize()
    return (time.perf_counter()-t0)/rep*1e6
print("case m n amort_us")
for name,m,n in CASES:
    torch.manual_seed(0)
    q=torch.randn(1,m,H,D,device="npu",dtype=torch.bfloat16)
    k=torch.randn(1,n,1,D,device="npu",dtype=torch.bfloat16)
    w=torch.rand(1,m,H,device="npu",dtype=torch.float32)
    md=c.lightning_indexer_metadata(H,1,D,TOPK,batch_size=1,max_seqlen_q=m,max_seqlen_k=n,
        layout_q="BSND",layout_k="BSND",mask_mode=0,cmp_ratio=1)
    call(q,k,w,md,m,n); torch.npu.synchronize()
    a=bench_amort(lambda: call(q,k,w,md,m,n))
    print(f"{name} {m} {n} {a:.1f}", flush=True)
