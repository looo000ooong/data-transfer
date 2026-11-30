import sys, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0, "/tmp/p12")
from reference import fp4_fake_quant
import indexer_fwd_v41 as M

m, n = int(sys.argv[1]), int(sys.argv[2])
torch.manual_seed(0)
q = fp4_fake_quant(torch.randn(m, 32, 128, dtype=torch.bfloat16)).npu()
k = fp4_fake_quant(torch.randn(n, 128, dtype=torch.bfloat16)).npu()
w = torch.rand(m, 32).float().npu()
cl = torch.full((m,), n, device="npu", dtype=torch.int32)
M.indexer_fwd_v41(q, k, w, cl, apply_mask=False)
torch.npu.synchronize()
print("done")
