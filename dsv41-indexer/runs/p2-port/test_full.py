import sys, time, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from indexer_fwd_v41 import indexer_fwd_v41
from reference import v41_indexer_score, fp4_fake_quant

H, D = 32, 128
CASES = [
    ("dec-512", 1, 512), ("dec-4k", 1, 4096), ("dec-16k", 1, 16384),
    ("dec-32k", 1, 32768), ("dec-64k", 1, 65536),
    ("pre-16-2k", 16, 2048), ("pre-16-4k", 16, 4096),
    ("pre-128-4k", 128, 4096), ("pre-128-8k", 128, 8192),
    ("pre-512-8k", 512, 8192), ("pre-512-16k", 512, 16384),
    ("pre-1024-16k", 1024, 16384),
]

def bench(fn, warmup=5, rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]

if __name__ == "__main__":
    print("case m n max_abs mask_ok kernel_us")
    for name, m, n in CASES:
        torch.manual_seed(0)
        q = torch.randn(m, H, D, device="npu", dtype=torch.bfloat16)
        k = torch.randn(n, D, device="npu", dtype=torch.bfloat16)
        w = torch.rand(m, H, device="npu", dtype=torch.float32)
        cl = torch.full((m,), n, device="npu", dtype=torch.int32)
        qq, kk = fp4_fake_quant(q), fp4_fake_quant(k)
        out = indexer_fwd_v41(qq, kk, w, cl)
        ref = v41_indexer_score(q, k, w, cl)
        torch.npu.synchronize()
        err = (out - ref).abs().max().item()
        mask_ok = torch.isfinite(out).all().item()
        t = bench(lambda: indexer_fwd_v41(qq, kk, w, cl))
        print(f"{name} {m} {n} {err:.3e} {mask_ok} {t:.1f}")
    # mask check
    m, n = 16, 4096
    q = torch.randn(m, H, D, device="npu", dtype=torch.bfloat16)
    k = torch.randn(n, D, device="npu", dtype=torch.bfloat16)
    w = torch.rand(m, H, device="npu", dtype=torch.float32)
    cl = torch.arange(1, m + 1, device="npu", dtype=torch.int32) * (n // (m + 1))
    out = indexer_fwd_v41(fp4_fake_quant(q), fp4_fake_quant(k), w, cl)
    ref = v41_indexer_score(q, k, w, cl)
    torch.npu.synchronize()
    idx = torch.arange(n, device="npu")
    expect_inf = idx.unsqueeze(0) >= cl.unsqueeze(1)
    ok = torch.equal(torch.isinf(out), expect_inf)
    print(f"mask-check m={m} n={n} mask_ok={ok} max_abs_valid={(out[~expect_inf]-ref[~expect_inf]).abs().max().item():.3e}")
