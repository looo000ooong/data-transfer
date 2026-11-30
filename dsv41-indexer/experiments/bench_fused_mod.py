import sys, time, torch, torch_npu, importlib
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0, "/tmp/p12")
from reference import fp4_fake_quant

H, D, TOPK = 32, 128, 512


def bench(fn, warmup=5, rep=15):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


for name in sys.argv[1].split(","):
    mod = importlib.import_module(name)
    for m, n in [(1024, 16384)]:
        torch.manual_seed(0)
        q = fp4_fake_quant(torch.randn(m, H, D, dtype=torch.bfloat16)).npu()
        k = fp4_fake_quant(torch.randn(n, D, dtype=torch.bfloat16)).npu()
        w = torch.rand(m, H).float().npu()
        cl = torch.full((m,), n, device="npu", dtype=torch.int32)
        try:
            mod.fused_fwd_topk(q, k, w, cl, TOPK); torch.npu.synchronize()
            t = bench(lambda: mod.fused_fwd_topk(q, k, w, cl, TOPK))
            print(f"{name:14s} {m}x{n} us {t:.1f}", flush=True)
        except Exception as e:
            print(f"{name:14s} ERR {str(e)[:120]}", flush=True)
