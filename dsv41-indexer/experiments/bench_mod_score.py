import sys, time, torch, torch_npu, importlib
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0, "/tmp/p12")
from reference import fp4_fake_quant


def bench(fn, warmup=5, rep=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


for name in sys.argv[1].split(","):
    mod = importlib.import_module(name)
    for m, n in [(1024, 16384), (512, 16384)]:
        torch.manual_seed(0)
        q = fp4_fake_quant(torch.randn(m, 32, 128, dtype=torch.bfloat16)).npu()
        k = fp4_fake_quant(torch.randn(n, 128, dtype=torch.bfloat16)).npu()
        w = torch.rand(m, 32).float().npu()
        cl = torch.full((m,), n, device="npu", dtype=torch.int32)
        mod.indexer_fwd_v41(q, k, w, cl, apply_mask=False); torch.npu.synchronize()
        t = bench(lambda: mod.indexer_fwd_v41(q, k, w, cl, apply_mask=False))
        print(f"{name:12s} {m}x{n} {t:.1f}", flush=True)
