"""Benchmark ours vs ops-transformer baseline on the P1-P8 shapes from
/home/w00933195/test.md (DeepSeek V4.1 Flash Lightning Indexer Fwd spec).

Semantics per spec:
  C = floor(L/r), K = min(512, C)
  prefill: row i sees floor((i+1)/r) compressed positions (causal)
  decode : row sees C positions
Our kernel: compress_lens = those visible counts, k padded to a multiple of 512.
Baseline  : mask_mode=3 + cmp_ratio=r for prefill, mask_mode=0 for decode.
"""
import sys, time, torch, torch_npu

sys.path.insert(0, "/home/w00933195/li920_py")
import cann_ops_transformer as c

sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from indexer_fwd_v41 import indexer_fwd_v41_topk, indexer_fwd_v41_topk_batched

FP4_LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def fp4_fake_quant(x, block=32):
    # torch_npu faults when these ops are chained without syncs; sync each step.
    dtype = x.dtype
    xf = x.float(); torch.npu.synchronize()
    shape = xf.shape
    g = xf.reshape(-1, shape[-1] // block, block); torch.npu.synchronize()
    amax = g.abs().amax(-1, keepdim=True).clamp(min=6.0 * (2.0 ** -126)); torch.npu.synchronize()
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 6.0))); torch.npu.synchronize()
    q = (g / scale).clamp(-6.0, 6.0); torch.npu.synchronize()
    levels = torch.tensor(FP4_LEVELS, dtype=torch.float32).to(x.device); torch.npu.synchronize()
    idx = (q.abs().unsqueeze(-1) - levels).abs().argmin(-1); torch.npu.synchronize()
    q = torch.sign(q) * levels[idx]; torch.npu.synchronize()
    return (q * scale).reshape(shape).to(dtype)


H, D = 32, 128
PAD = 512

# id, B, S, L, r, role
CASES = [
    ("P1", 1, 512, 512, 2, "normal"),
    ("P2", 1, 4096, 4096, 2, "normal"),
    ("P3", 4, 2048, 2048, 1, "source"),
    ("P4", 1, 1, 2048, 1, "source"),
    ("P5", 16, 1, 4096, 2, "normal"),
    ("P6", 1, 1, 65536, 2, "normal"),
    ("P7", 1, 1, 32768, 1, "source"),
    ("P8", 1, 1, 32768, 1, "consumer"),
]


def make_inputs(B, S, C, r, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(B, S, H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(B, C, 1, D, dtype=torch.bfloat16).npu()
    w = torch.rand(B, S, H, dtype=torch.float32).npu()
    return q, k, w


def visible_lens(S, C, r):
    if S == 1:
        return torch.full((1,), C, dtype=torch.int32)
    return torch.tensor([(i + 1) // r for i in range(S)], dtype=torch.int32)


def bench_amort(fn, warm=3, rep=10):
    for _ in range(warm):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(rep):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / rep * 1e6


def baseline_call(q, k, w, B, S, C, K, r, prefill):
    mm = 3 if prefill else 0
    cr = r if prefill else 1
    res = None
    if prefill and cr > 1:
        res = torch.full((B,), (S % cr), dtype=torch.int32).npu()
    md = c.lightning_indexer_metadata(
        H, 1, D, K, cmp_residual_k=res, batch_size=B,
        max_seqlen_q=S, max_seqlen_k=C, layout_q="BSND", layout_k="BSND",
        mask_mode=mm, cmp_ratio=cr)
    def fn():
        return c.lightning_indexer(
            q, k, w, K, cmp_residual_k=res, metadata=md, max_seqlen_q=S,
            layout_q="BSND", layout_k="BSND", mask_mode=mm, cmp_ratio=cr,
            return_value=1)
    return fn


def run_baseline(q, k, w, B, S, C, K, r, prefill):
    fn = baseline_call(q, k, w, B, S, C, K, r, prefill)
    idx, val = fn()
    torch.npu.synchronize()
    t = bench_amort(fn)
    return idx, val, t


def run_ours(q, k, w, B, S, C, K, r, prefill):
    qq = fp4_fake_quant(q)                 # [B,S,H,D]
    kk = fp4_fake_quant(k[:, :, 0, :])     # [B,C,D]
    if S == 1:
        lens = torch.full((B, S), C, dtype=torch.int32)
    else:
        lens = torch.tensor([[(i + 1) // r for i in range(S)] for _ in range(B)], dtype=torch.int32)
    ln = lens.npu()
    if B == 1:
        n_pad = ((C + PAD - 1) // PAD) * PAD
        k1 = kk[0]
        if n_pad > C:
            k1 = torch.cat([k1, k1.new_zeros(n_pad - C, D)], dim=0)
        def fn():
            return indexer_fwd_v41_topk(qq[0], k1, w[0], ln[0], topk=K)
    else:
        def fn():
            return indexer_fwd_v41_topk_batched(qq, kk, w, ln, topk=K)
    fn(); torch.npu.synchronize()
    t = bench_amort(fn)
    return fn(), t


def main():
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    print("case B S L C K role  base_us  ours_us  ratio(base/ours)", flush=True)
    for cid, B, S, L, r, role in CASES:
        if only and cid not in only:
            continue
        C = L // r
        K = min(512, C)
        if C == 0:
            print(f"{cid} {B} {S} {L} 0 0 {role} skip(C=0)", flush=True)
            continue
        prefill = S > 1
        q, k, w = make_inputs(B, S, C, r)
        try:
            bidx, bval, tb = run_baseline(q, k, w, B, S, C, K, r, prefill)
        except Exception as e:
            print(f"{cid} baseline ERR {str(e)[:140]}", flush=True)
            continue
        try:
            _, to = run_ours(q, k, w, B, S, C, K, r, prefill)
        except Exception as e:
            print(f"{cid} ours ERR {str(e)[:140]}", flush=True)
            continue
        print(f"{cid} {B} {S} {L} {C} {K} {role}  {tb:.1f}  {to:.1f}  {tb/to:.2f}", flush=True)


if __name__ == "__main__":
    main()
