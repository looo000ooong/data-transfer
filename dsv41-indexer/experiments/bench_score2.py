import sys, time, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from reference import fp4_fake_quant
import indexer_fwd_v41 as M


def bench(fn, warmup=5, rep=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


for m, n in [(1024, 16384), (512, 16384)]:
    torch.manual_seed(0)
    q = fp4_fake_quant(torch.randn(m, 32, 128, dtype=torch.bfloat16)).npu()
    k = fp4_fake_quant(torch.randn(n, 128, dtype=torch.bfloat16)).npu()
    w = torch.rand(m, 32).float().npu()
    cl = torch.full((m,), n, device="npu", dtype=torch.int32)
    M.indexer_fwd_v41(q, k, w, cl, apply_mask=False); torch.npu.synchronize()
    t_nomask = bench(lambda: M.indexer_fwd_v41(q, k, w, cl, apply_mask=False))
    M.indexer_fwd_v41(q, k, w, cl, apply_mask=True); torch.npu.synchronize()
    t_mask = bench(lambda: M.indexer_fwd_v41(q, k, w, cl, apply_mask=True))
    print(f"{m}x{n} score_nomask {t_nomask:.1f} score_mask {t_mask:.1f} (mask {t_mask-t_nomask:.1f})", flush=True)
