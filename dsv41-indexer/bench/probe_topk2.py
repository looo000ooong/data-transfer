import sys, time, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/tmp/p12/audit")
import indexer_fwd_v41 as BASE
import topk2 as NEW

def tm(fn, warm=5, rep=20):
    for _ in range(warm): fn()
    torch.npu.synchronize()
    ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2], ts[0], ts[-1]

def ref(lg, cl, k):
    m,n=lg.shape
    oi=torch.full((m,k),-1,dtype=torch.int32); ov=torch.full((m,k),float("-inf"))
    for r in range(m):
        c=int(cl[r])
        if c<=0: continue
        kk=min(k,c); idx=torch.sort(torch.topk(lg[r,:c],kk).indices).values
        oi[r,:kk]=idx.to(torch.int32); ov[r,:kk]=lg[r,idx]
    return oi,ov

def chk(tag,lg,cl,k):
    oi,ov=NEW.topk_tl(lg,k,cl); ri,rv=ref(lg.cpu(),cl.cpu(),k)
    oi=oi.cpu(); ov=ov.cpu()
    bad=0
    for r in range(lg.shape[0]):
        if not torch.equal(oi[r],ri[r]): bad+=1
        else:
            m=ri[r]>=0
            if not torch.allclose(ov[r][m],rv[r][m],atol=1e-3): bad+=1
    print(f"  [{tag}] new bad_rows={bad}/{lg.shape[0]}",flush=True)
    return bad

def correctness():
    torch.manual_seed(1); n,k=2048,512
    cls=[0,1,2,63,64,65,127,128,129,255,256,257,448,449,511,512,513,1023,2047,2048]
    lg=torch.rand(len(cls),n)*3.0
    b=chk("cl-matrix n=2048",lg.npu(),torch.tensor(cls,dtype=torch.int32).npu(),k)
    # P2
    lg2=torch.rand(4096,2048)*3.0
    cl2=torch.tensor([(i+1)//2 for i in range(4096)],dtype=torch.int32)
    b+=chk("P2",lg2.npu(),cl2.npu(),k)
    # P3
    lg3=torch.rand(8192,2048)*3.0
    cl3=torch.tensor([((i%2048)+1) for i in range(8192)],dtype=torch.int32)
    b+=chk("P3",lg3.npu(),cl3.npu(),k)
    # P1 k=256
    lg4=torch.rand(512,512)*3.0
    cl4=torch.tensor([(i+1)//2 for i in range(512)],dtype=torch.int32)
    b+=chk("P1",lg4.npu(),cl4.npu(),256)
    print(f"  TOTAL_BAD={b}",flush=True)

def bench(name,m,n,cl,k):
    torch.manual_seed(0)
    lg=torch.rand(m,n).npu(); cln=cl.npu()
    print(f"== {name} m={m} n={n} k={k}",flush=True)
    for mod in (BASE,NEW):
        fn=lambda: mod.topk_tl(lg,k,cln); fn(); torch.npu.synchronize()
        med,lo,hi=tm(fn)
        print(f"  {mod.__name__}: med={med:.1f} min={lo:.1f} max={hi:.1f} us",flush=True)

correctness()
bench("P1",512,512,torch.tensor([(i+1)//2 for i in range(512)],dtype=torch.int32),256)
bench("P2",4096,2048,torch.tensor([(i+1)//2 for i in range(4096)],dtype=torch.int32),512)
bench("P3",8192,2048,torch.tensor([((i%2048)+1) for i in range(8192)],dtype=torch.int32),512)
bench("P6",1,32768,torch.tensor([32768],dtype=torch.int32),512)
