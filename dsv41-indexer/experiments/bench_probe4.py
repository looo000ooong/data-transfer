import sys, time, torch, torch_npu
sys.path.insert(0,"/tmp/p12"); import probe4
def bench(fn,warmup=5,rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
m,n,k=1024,16384,512
q=torch.randn(m*32,128,dtype=torch.bfloat16).npu(); kk=torch.randn(n,128,dtype=torch.bfloat16).npu()
o=torch.empty((m,n),device="npu",dtype=torch.float32)
ov=torch.zeros((m,k),device="npu",dtype=torch.float32); oi=torch.zeros((m,k),device="npu",dtype=torch.int32)
for usedc in [0,1]:
    try:
        fn=probe4._probe4(m,n,k,32,usedc); fn(q,kk,o,ov,oi); torch.npu.synchronize()
        t=bench(lambda: fn(q,kk,o,ov,oi)); print(f"usedc {usedc} us {t:.1f}",flush=True)
    except Exception as e:
        print(f"usedc {usedc} ERR {str(e)[:160]}",flush=True)
