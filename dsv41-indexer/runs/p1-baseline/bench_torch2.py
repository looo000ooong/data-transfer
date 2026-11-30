import time, torch, torch_npu
from reference import v41_indexer_score, ref_score, fp4_fake_quant

CASES = [
    ("dec-512", 1, 512), ("dec-4k", 1, 4096), ("dec-16k", 1, 16384),
    ("dec-32k", 1, 32768), ("dec-64k", 1, 65536),
    ("pre-16-2k", 16, 2048), ("pre-16-4k", 16, 4096),
    ("pre-128-4k", 128, 4096), ("pre-128-8k", 128, 8192),
    ("pre-512-8k", 512, 8192), ("pre-512-16k", 512, 16384),
    ("pre-1024-16k", 1024, 16384),
]
H, D = 32, 128

def bench(fn, warmup=5, rep=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]

if __name__ == "__main__":
    print("case m n full_us score_only_us quant_us")
    for name, m, n in CASES:
        q = torch.randn(m, H, D, device="npu", dtype=torch.bfloat16)
        k = torch.randn(n, D, device="npu", dtype=torch.bfloat16)
        w = torch.rand(m, H, device="npu", dtype=torch.float32)
        cl = torch.full((m,), n, device="npu", dtype=torch.int32)
        qq, kk = fp4_fake_quant(q), fp4_fake_quant(k)
        full = bench(lambda: v41_indexer_score(q, k, w, cl))
        score = bench(lambda: ref_score(qq, kk, w, cl))
        quant = bench(lambda: (fp4_fake_quant(q), fp4_fake_quant(k)))
        print(f"{name} {m} {n} {full:.1f} {score:.1f} {quant:.1f}")
