import sys, time, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p3-analysis")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from variant_c2 import indexer_c2
from indexer_fwd_v41 import indexer_fwd_v41
from reference import fp4_fake_quant

H, D = 32, 128
CASES = [("dec-4k",1,4096),("dec-64k",1,65536),("pre-16-4k",16,4096),
         ("pre-128-4k",128,4096),("pre-128-8k",128,8192),
         ("pre-512-16k",512,16384),("pre-1024-16k",1024,16384)]

def bench(fn, warmup=5, rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]

if __name__ == "__main__":
    print("case m n C1_us C2_us")
    for name,m,n in CASES:
        torch.manual_seed(0)
        q=torch.randn(m,H,D,device="npu",dtype=torch.bfloat16)
        k=torch.randn(n,D,device="npu",dtype=torch.bfloat16)
        w=torch.rand(m,H,device="npu",dtype=torch.float32)
        qq,kk=fp4_fake_quant(q),fp4_fake_quant(k)
        cl=torch.full((m,),n,device="npu",dtype=torch.int32)
        o2=indexer_c2(qq,kk,w); o1=indexer_fwd_v41(qq,kk,w,cl,apply_mask=False)
        torch.npu.synchronize()
        err=(o2-o1).abs().max().item()
        t1=bench(lambda: indexer_fwd_v41(qq,kk,w,cl,apply_mask=False))
        t2=bench(lambda: indexer_c2(qq,kk,w))
        print(f"{name} {m} {n} {t1:.1f} {t2:.1f} err={err:.2e}")
