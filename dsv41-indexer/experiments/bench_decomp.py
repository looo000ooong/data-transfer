import sys, time, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p12-develop")
from reference import fp4_fake_quant
from indexer_fwd_v41 import indexer_fwd_v41, indexer_fwd_v41_topk
from topk_clean import topk_tl
import cann_ops_transformer as c

H, D, TOPK = 32, 128, 512


def bench(fn, warmup=5, rep=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


def cann_call(q, k, w, md, m):
    return c.lightning_indexer(q, k, w, TOPK, metadata=md, max_seqlen_q=m,
        layout_q="BSND", layout_k="BSND", mask_mode=0, cmp_ratio=1, return_value=1)


print("case score topk sum e2e overhead cann  score/cann e2e/cann")
for name, m, n in [("dec-512", 1, 512), ("dec-4k", 1, 4096), ("dec-16k", 1, 16384), ("pre-512-16k", 512, 16384), ("pre-1024-16k", 1024, 16384)]:
    torch.manual_seed(0)
    q2 = fp4_fake_quant(torch.randn(m, H, D, dtype=torch.bfloat16)).npu()
    k2 = fp4_fake_quant(torch.randn(n, D, dtype=torch.bfloat16)).npu()
    q = q2.view(1, m, H, D); k = k2.view(1, n, 1, D)
    w = torch.rand(1, m, H, device="npu", dtype=torch.float32)
    md = c.lightning_indexer_metadata(H, 1, D, TOPK, batch_size=1, max_seqlen_q=m, max_seqlen_k=n,
        layout_q="BSND", layout_k="BSND", mask_mode=0, cmp_ratio=1)
    cann_call(q, k, w, md, m); torch.npu.synchronize()
    t_cann = bench(lambda: cann_call(q, k, w, md, m))

    qq = q[0]; kk = k[0, :, 0, :]; ww = w[0]
    cl = torch.full((m,), n, device="npu", dtype=torch.int32)
    logits = indexer_fwd_v41(qq, kk, ww, cl); torch.npu.synchronize()
    t_score = bench(lambda: indexer_fwd_v41(qq, kk, ww, cl))
    t_topk = bench(lambda: topk_tl(logits, TOPK))
    t_e2e = bench(lambda: indexer_fwd_v41_topk(qq, kk, ww, cl, TOPK))
    print(f"{name} {t_score:.1f} {t_topk:.1f} {t_score+t_topk:.1f} {t_e2e:.1f} {t_e2e-t_score-t_topk:.1f} "
          f"{t_cann:.1f} {t_score/t_cann:.2f} {t_e2e/t_cann:.2f}", flush=True)
