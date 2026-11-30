import sys, torch, torch_npu
sys.path.insert(0, "/tmp/p12")
import c10_split_mod as M
H, D, BLK_N, NB, QG = 32, 128, 512, 28, 2
m, n = 1024, 16384
q = torch.randn(m * H, D, dtype=torch.bfloat16).npu()
k = torch.randn(n, D, dtype=torch.bfloat16).npu()
w = torch.rand(m, H, dtype=torch.float32).npu()
o = torch.empty((m * n,), dtype=torch.float32).npu()
fn = M._score_split(H, D, BLK_N, NB, 16, 32, QG, m, n, 2)
for _ in range(3):
    fn(q, k, w, o)
torch.npu.synchronize()
fn(q, k, w, o)
torch.npu.synchronize()
