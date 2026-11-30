import sys, time, torch, torch_npu
sys.path.insert(0, "/tmp/p12")
import probe

def bench(fn, warmup=5, rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]

m,n=1024,16384
q=torch.randn(m*32,128,dtype=torch.bfloat16).npu()
k=torch.randn(n,128,dtype=torch.bfloat16).npu()
o=torch.empty((m,n),device="npu",dtype=torch.float32)
sink=torch.empty((m,),device="npu",dtype=torch.float32)
for heavy in [0,1,2,4,8]:
    try:
        fn=probe._probe(m,n,heavy)
        fn(q,k,o,sink); torch.npu.synchronize()
        t=bench(lambda: fn(q,k,o,sink))
        print(f"heavy {heavy} us {t:.1f}",flush=True)
    except Exception as e:
        print(f"heavy {heavy} ERR {str(e)[:150]}",flush=True)
