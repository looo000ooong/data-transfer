import sys, time, torch, torch_npu
sys.path.insert(0, "/tmp/p12/audit")
import causal as C
H, D = 32, 128

def tm(fn, warm=5, rep=20):
    for _ in range(warm): fn()
    torch.npu.synchronize()
    ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2], ts[0], ts[-1]

def run(name, bsz, rows, n, r, mc, gpc):
    torch.manual_seed(0)
    q = torch.randn(bsz*rows*H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(bsz*n, D, dtype=torch.bfloat16).npu()
    w = torch.rand(bsz*rows, H, dtype=torch.float32).npu()
    lg = torch.empty((bsz*rows*n,), device="npu", dtype=torch.float32)
    print(f"== {name} bsz={bsz} rows={rows} n={n} r={r} mc={mc} gpc={gpc}", flush=True)
    out={}
    for tag, cr in (("dense",0),("causal",r)):
        fn = C._score_kernel_big(H,D,512,C.NUM_BLOCKS,mc,gpc,2,rows,n,bsz,cr)
        fn(q,k,w,lg); torch.npu.synchronize()
        med,lo,hi = tm(lambda: fn(q,k,w,lg))
        print(f"  {tag}: med={med:.1f} min={lo:.1f} max={hi:.1f} us", flush=True)
        out[tag]=lg.clone()
    # correctness on visible region
    d=out["dense"].reshape(bsz*rows,n); c=out["causal"].reshape(bsz*rows,n)
    maxdiff=0.0; bad=0
    for bi in range(bsz):
        for i in range(rows):
            cl=(i+1)//r
            if cl<=0: continue
            row=bi*rows+i
            dd=(d[row,:cl]-c[row,:cl]).abs().max().item()
            maxdiff=max(maxdiff,dd)
            if dd>1e-2: bad+=1
    print(f"  visible-region maxdiff={maxdiff:.4g} bad_rows={bad}", flush=True)

run("P2", 1, 4096, 2048, 2, 128, 16)
run("P3", 4, 2048, 2048, 1, 128, 8)
