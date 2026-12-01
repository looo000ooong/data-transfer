import sys, time, torch, torch_npu
sys.path.insert(0,"/tmp/p12/audit")
import score_vis as V, causal as C
H,D=32,128
def tm(fn,warm=5,rep=20):
    for _ in range(warm): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2],ts[0],ts[-1]
def run(name,bsz,rows,n,r,mc,gpc):
    torch.manual_seed(0)
    q=torch.randn(bsz*rows*H,D,dtype=torch.bfloat16).npu()
    k=torch.randn(bsz*n,D,dtype=torch.bfloat16).npu()
    w=torch.rand(bsz*rows,H,dtype=torch.float32).npu()
    vis=torch.tensor([[ (i+1)//r for i in range(rows)] for _ in range(bsz)],dtype=torch.int32).reshape(-1).npu()
    lg=torch.empty((bsz*rows*n,),device="npu",dtype=torch.float32)
    print(f"== {name} bsz={bsz} rows={rows} n={n} r={r}",flush=True)
    outs={}
    # dense
    fd=V._score_kernel_big(H,D,512,V.NUM_BLOCKS,mc,gpc,2,rows,n,bsz,0)
    fd(q,k,w,vis,lg); torch.npu.synchronize()
    m0,lo,hi=tm(lambda: fd(q,k,w,vis,lg)); print(f"  dense : {m0:.1f} ({lo:.1f}-{hi:.1f})",flush=True); outs["dense"]=lg.clone()
    # vis
    fv=V._score_kernel_big(H,D,512,V.NUM_BLOCKS,mc,gpc,2,rows,n,bsz,1)
    fv(q,k,w,vis,lg); torch.npu.synchronize()
    m1,lo,hi=tm(lambda: fv(q,k,w,vis,lg)); print(f"  vis   : {m1:.1f} ({lo:.1f}-{hi:.1f})",flush=True); outs["vis"]=lg.clone()
    # causal_r reference
    fc=C._score_kernel_big(H,D,512,C.NUM_BLOCKS,mc,gpc,2,rows,n,bsz,r)
    fc(q,k,w,lg); torch.npu.synchronize()
    m2,lo,hi=tm(lambda: fc(q,k,w,lg)); print(f"  causal: {m2:.1f} ({lo:.1f}-{hi:.1f})",flush=True); outs["causal"]=lg.clone()
    d=outs["dense"].reshape(bsz*rows,n); v=outs["vis"].reshape(bsz*rows,n); c=outs["causal"].reshape(bsz*rows,n)
    md=0; bd=0
    for bi in range(bsz):
        for i in range(rows):
            cl=(i+1)//r
            if cl<=0: continue
            row=bi*rows+i
            dd=(d[row,:cl]-v[row,:cl]).abs().max().item(); md=max(md,dd)
            if dd>1e-2: bd+=1
            dc=(c[row,:cl]-v[row,:cl]).abs().max().item()
            if dc>1e-2: bd+=1
    print(f"  visible maxdiff={md:.4g} bad={bd}",flush=True)
run("P2",1,4096,2048,2,128,16)
run("P3",4,2048,2048,1,128,8)
