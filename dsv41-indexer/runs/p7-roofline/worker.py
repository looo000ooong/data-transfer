import sys, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
from reference import fp4_fake_quant
from indexer_fwd_v41 import indexer_fwd_v41

m, n = int(sys.argv[1]), int(sys.argv[2])
torch.manual_seed(0)
q = fp4_fake_quant(torch.randn(m, 32, 128, device="npu", dtype=torch.bfloat16))
k = fp4_fake_quant(torch.randn(n, 128, device="npu", dtype=torch.bfloat16))
w = torch.rand(m, 32, device="npu", dtype=torch.float32)
cl = torch.full((m,), n, device="npu", dtype=torch.int32)
torch.npu.synchronize()
out = indexer_fwd_v41(q, k, w, cl)
torch.npu.synchronize()
print("DONE", out.shape, out.dtype, float(out[0,0]))
