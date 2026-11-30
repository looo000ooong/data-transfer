import sys, time, torch, torch_npu
import cann_ops_transformer as c
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from indexer_fwd_v41 import indexer_fwd_v41
from reference import fp4_fake_quant

H, D, TOPK = 32, 128, 512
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

def cann_call(q, k, w, md, m, n):
    return c.lightning_indexer(q, k, w, TOPK, metadata=md, max_seqlen_q=m,
        layout_q="BSND", layout_k="BSND", mask_mode=0, cmp_ratio=1, return_value=1)

if __name__ == "__main__":
    print("case m n cann_us cann_meta_us c2_us c2_topk_us")
    for name, m, n in CASES:
        torch.manual_seed(0)
        q = torch.randn(1, m, H, D, device="npu", dtype=torch.bfloat16)
        k = torch.randn(1, n, 1, D, device="npu", dtype=torch.bfloat16)
        w = torch.rand(1, m, H, device="npu", dtype=torch.float32)
        md = c.lightning_indexer_metadata(H, 1, D, TOPK, batch_size=1,
            max_seqlen_q=m, max_seqlen_k=n, layout_q="BSND", layout_k="BSND",
            mask_mode=0, cmp_ratio=1)
        out = cann_call(q, k, w, md, m, n)
        torch.npu.synchronize()
        assert out[0].shape == (1, m, 1, TOPK), out[0].shape
        t_cann = bench(lambda: cann_call(q, k, w, md, m, n))
        t_meta = bench(lambda: c.lightning_indexer_metadata(H, 1, D, TOPK, batch_size=1,
            max_seqlen_q=m, max_seqlen_k=n, layout_q="BSND", layout_k="BSND",
            mask_mode=0, cmp_ratio=1))
        qq = fp4_fake_quant(q[0]); kk = fp4_fake_quant(k[0, :, 0, :])
        ww = w[0]
        cl = torch.full((m,), n, device="npu", dtype=torch.int32)
        t_c2 = bench(lambda: indexer_fwd_v41(qq, kk, ww, cl))
        t_topk = bench(lambda: torch.topk(indexer_fwd_v41(qq, kk, ww, cl), TOPK, dim=1))
        print(f"{name} {m} {n} {t_cann:.1f} {t_meta:.1f} {t_c2:.1f} {t_topk:.1f}")
