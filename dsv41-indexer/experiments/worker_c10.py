import sys, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
import indexer_fwd_v41 as C10
H, D, BLK_N, NB, QG = 32, 128, 512, 28, 2
m, n = 1024, 16384
q = torch.randn(m * H, D, dtype=torch.bfloat16).npu()
k = torch.randn(n, D, dtype=torch.bfloat16).npu()
w = torch.rand(m, H, dtype=torch.float32).npu()
o = torch.empty((m * n,), dtype=torch.float32).npu()
fn = C10._score_kernel_big(H, D, BLK_N, NB, 16, 32, QG, m, n)
for _ in range(3):
    fn(q, k, w, o)
torch.npu.synchronize()
fn(q, k, w, o)
torch.npu.synchronize()
