import sys, time, torch, torch_npu
sys.path.insert(0,"/tmp/p12"); import probe5
def bench(fn,warmup=5,rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
m,n=1024,16384
q=torch.randn(m*32,128,dtype=torch.bfloat16).npu(); kk=torch.randn(n,128,dtype=torch.bfloat16).npu()
o=torch.empty((m,n),device="npu",dtype=torch.float32); sink=torch.empty((m,),device="npu",dtype=torch.float32)
for op in ["none","chist","scatter"]:
  for reps in [4,16]:
    try:
        fn=probe5._probe5(m,n,op,reps); fn(q,kk,o,sink); torch.npu.synchronize()
        t=bench(lambda: fn(q,kk,o,sink)); print(f"{op} reps {reps} us {t:.1f}",flush=True)
    except Exception as e:
        print(f"{op} reps {reps} ERR {str(e)[:140]}",flush=True)
