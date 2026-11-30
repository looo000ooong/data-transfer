import sys, time, torch, torch_npu, importlib
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p12-develop")
sys.path.insert(0, "/tmp/p12")
mod = importlib.import_module(sys.argv[1] if len(sys.argv)>1 else "topk_rowub")

def bench(fn, warmup=5, rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize(); ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]

for m,n,k in [(1024,16384,512),(512,16384,512),(16,4096,512)]:
    torch.manual_seed(0)
    x = torch.randn(m,n,device="npu",dtype=torch.float32)
    idx, val = mod.topk_tl(x, k); torch.npu.synchronize()
    # reference: top-k values (sorted desc) must match multiset
    ref = torch.topk(x, k, dim=1).values
    got = torch.sort(val, dim=1, descending=True).values
    vdiff = (ref-got).abs().max().item()
    # ascending index check
    asc = bool(torch.all(idx[:,1:] >= idx[:,:-1]))
    # values at idx match
    gather = torch.gather(x, 1, idx.long())
    gdiff = (torch.sort(gather,dim=1,descending=True).values - ref).abs().max().item()
    t = bench(lambda: mod.topk_tl(x, k))
    print(f"{m}x{n} k{k} us {t:.1f} vdiff {vdiff:.2e} gdiff {gdiff:.2e} asc {asc}", flush=True)
