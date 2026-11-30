import sys, time, importlib, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0, "/tmp/p12")
from reference import ref_score, fp4_fake_quant

MOD = sys.argv[1] if len(sys.argv) > 1 else "fused_rowouter2"
FM = importlib.import_module(MOD)


def bench(fn, warm=5, rep=20):
    for _ in range(warm):
        fn()
    torch.npu.synchronize(); ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


CASES = [("pre-16-4k", 16, 4096), ("pre-128-8k", 128, 8192),
         ("pre-512-16k", 512, 16384), ("pre-1024-16k", 1024, 16384)]
print(f"== {MOD}")
print("case set_ok asc valerr e2e_us")
for name, m, n in CASES:
    torch.manual_seed(0)
    q = fp4_fake_quant(torch.randn(m, 32, 128, dtype=torch.bfloat16)).npu()
    k = fp4_fake_quant(torch.randn(n, 128, dtype=torch.bfloat16)).npu()
    w = torch.rand(m, 32).float().npu()
    cl = torch.full((m,), n, device="npu", dtype=torch.int32)
    idx, val = FM.fused_fwd_topk(q, k, w, cl, 512)
    ref = ref_score(q, k, w, cl)
    rv, ri = torch.topk(ref, 512, dim=-1)
    torch.npu.synchronize()
    iv = idx.cpu(); vv = val.cpu(); ric = ri.cpu()
    set_ok = all(set(iv[r].tolist()) == set(ric[r].tolist()) for r in range(m))
    asc = all(bool(torch.all(iv[r][1:] >= iv[r][:-1])) for r in range(m))
    g = torch.gather(ref.cpu(), 1, iv.long()); verr = (g - vv).abs().max().item()
    t = bench(lambda: FM.fused_fwd_topk(q, k, w, cl, 512))
    print(f"{name:12s} {set_ok} {asc} {verr:.2e} {t:.1f}", flush=True)
