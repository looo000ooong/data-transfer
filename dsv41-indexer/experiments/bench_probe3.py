import sys, time, torch, torch_npu
sys.path.insert(0,"/tmp/p12"); import probe3
def bench(fn,warmup=5,rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]
m,n=1024,16384
q=torch.randn(m*32,128,dtype=torch.bfloat16).npu(); k=torch.randn(n,128,dtype=torch.bfloat16).npu()
o=torch.empty((m,n),device="npu",dtype=torch.float32); sink=torch.empty((m,),device="npu",dtype=torch.float32)
# keep total reps constant (32) but split into passes
for passes,reps in [(1,32),(4,8),(8,4),(16,2)]:
    try:
        fn=probe3._probe3(m,n,passes,reps); fn(q,k,o,sink); torch.npu.synchronize()
        t=bench(lambda: fn(q,k,o,sink)); print(f"passes {passes} reps {reps} us {t:.1f}",flush=True)
    except Exception as e:
        print(f"passes {passes} ERR {str(e)[:120]}",flush=True)
