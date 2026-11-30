import sys, time, torch, torch_npu, importlib

M, N, K = 1024, 16384, 512


def bench(fn, warmup=5, rep=15):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


torch.manual_seed(0)
x = torch.randn(M, N, device="npu", dtype=torch.float32)
for keep in [0, 1, 2, 3, 4, 5, 6]:
    try:
        mod = importlib.import_module(f"tk_t{keep}")
        mod.topk_tl(x, K); torch.npu.synchronize()
        t = bench(lambda: mod.topk_tl(x, K))
        print(f"keep {keep} us {t:.1f}", flush=True)
    except Exception as e:
        print(f"keep {keep} ERR {str(e)[:120]}", flush=True)
