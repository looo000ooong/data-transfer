import sys, time, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
import indexer_fwd_v41 as M
H, D = 32, 128

def tm(fn, warm=3, rep=10):
    for _ in range(warm): fn()
    torch.npu.synchronize()
    ts=[]
    for _ in range(rep):
        t0=time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2]

def case(B, S, C, r, K):
    torch.manual_seed(0)
    q = torch.randn(B, S, H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(B, C, D, dtype=torch.bfloat16).npu()
    w = torch.rand(B, S, H, dtype=torch.float32).npu()
    if S == 1:
        lens = torch.full((B, S), C, dtype=torch.int32)
    else:
        lens = torch.tensor([[(i + 1) // r for i in range(S)] for _ in range(B)], dtype=torch.int32)
    ln = lens.npu()
    # logits: batched vs per-batch
    lg_b = M.indexer_fwd_v41_batched(q, k, w, ln, apply_mask=True)
    lg_s = torch.stack([M.indexer_fwd_v41(q[b], k[b], w[b], ln[b], apply_mask=True) for b in range(B)])
    torch.npu.synchronize()
    neg_ok = ((lg_b == float("-inf")) == (lg_s == float("-inf"))).all().item()
    fin = lg_s != float("-inf")
    maxdiff = (lg_b[fin] - lg_s[fin]).abs().max().item() if fin.any() else 0.0
    # topk compare with all positions valid (no -inf ties); K must be a multiple of 64
    lfull = torch.full((B, S), C, dtype=torch.int32).npu()
    bi, bv = M.indexer_fwd_v41_topk_batched(q, k, w, lfull, topk=K)
    si = torch.stack([M.indexer_fwd_v41_topk(q[b], k[b], w[b], lfull[b], topk=K)[0] for b in range(B)])
    torch.npu.synchronize()
    idx_ok = (si == bi).all().item()
    t_single = tm(lambda: [M.indexer_fwd_v41_topk(q[b], k[b], w[b], ln[b], topk=K) for b in range(B)])
    t_batch = tm(lambda: M.indexer_fwd_v41_topk_batched(q, k, w, ln, topk=K))
    print(f"B={B} S={S} C={C} K={K} neg_ok={neg_ok} maxdiff={maxdiff:.1e} idx_ok={idx_ok} single={t_single:.1f} batch={t_batch:.1f}", flush=True)

case(2, 4, 512, 2, 64)
case(4, 8, 1024, 2, 64)
case(16, 1, 2048, 2, 64)
case(4, 2048, 2048, 1, 64)
case(4, 2048, 2048, 1, 512)
