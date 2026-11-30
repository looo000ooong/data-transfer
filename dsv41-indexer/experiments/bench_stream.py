import sys, time, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0, "/tmp/p12")
from reference import fp4_fake_quant
import indexer_fwd_v41 as K
H,D,TOPK=32,128,512

def bench(fn, warmup=5, rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]

for m,n in [(1024,16384),(512,16384)]:
    torch.manual_seed(0)
    q=fp4_fake_quant(torch.randn(m,H,D,dtype=torch.bfloat16)).npu()
    k=fp4_fake_quant(torch.randn(n,D,dtype=torch.bfloat16)).npu()
    w=torch.rand(m,H).float().npu()
    cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    # single stream baseline
    def single():
        lg=K.indexer_fwd_v41(q,k,w,cl); return K.topk_tl(lg,TOPK)
    single(); torch.npu.synchronize()
    t1=bench(single)
    # two-stream split: score half1 -> topk half1 on s1; score half2 -> topk half2 on s2
    s1=torch.npu.Stream(); s2=torch.npu.Stream()
    h=m//2
    def two():
        with torch.npu.stream(s1):
            lg1=K.indexer_fwd_v41(q[:h].contiguous(),k,w[:h].contiguous(),cl[:h])
            K.topk_tl(lg1,TOPK)
        with torch.npu.stream(s2):
            lg2=K.indexer_fwd_v41(q[h:].contiguous(),k,w[h:].contiguous(),cl[h:])
            K.topk_tl(lg2,TOPK)
        torch.npu.current_stream().wait_stream(s1); torch.npu.current_stream().wait_stream(s2)
    two(); torch.npu.synchronize()
    t2=bench(two)
    print(f"{m}x{n} single {t1:.1f} twostream {t2:.1f}",flush=True)
