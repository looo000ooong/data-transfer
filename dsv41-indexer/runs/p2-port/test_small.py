import sys, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from indexer_fwd_v41 import indexer_fwd_v41
from reference import v41_indexer_score, fp4_fake_quant

H, D = 32, 128
for m, n in [(1, 512), (8, 512), (16, 2048), (16, 4096)]:
    torch.manual_seed(0)
    q = torch.randn(m, H, D, device="npu", dtype=torch.bfloat16)
    k = torch.randn(n, D, device="npu", dtype=torch.bfloat16)
    w = torch.rand(m, H, device="npu", dtype=torch.float32)
    cl = torch.full((m,), n, device="npu", dtype=torch.int32)
    out = indexer_fwd_v41(fp4_fake_quant(q), fp4_fake_quant(k), w, cl)
    ref = v41_indexer_score(q, k, w, cl)
    torch.npu.synchronize()
    err = (out - ref).abs().max().item()
    print(f"m={m} n={n}: max_abs={err:.3e} ref_absmax={ref.abs().max().item():.3f}")
