import sys, torch, torch_npu
sys.path.insert(0, "/tmp/p12")
import probe_rowouter2_split13 as P

M, N, H, D = P.M, P.N, P.H, P.D
torch.manual_seed(0)
q = torch.randn(M * H, D, dtype=torch.bfloat16).npu()
k = torch.randn(N, D, dtype=torch.bfloat16).npu()
w = torch.rand(M, H, dtype=torch.float32).npu()
o = torch.empty((M * N,), dtype=torch.float32).npu()
fn = P._k(2, 2)
fn(q, k, w, o)
torch.npu.synchronize()

# reference: o[m,n] = sum_h relu(q[m,h,:] . k[n,:]) * w[m,h]
qq = q.float().reshape(M, H, D)
kk = k.float()
s = torch.einsum("mhd,nd->mhn", qq, kk).relu() * w.unsqueeze(-1)
ref = s.sum(1)
got = o.reshape(M, N)
err = (got - ref).abs().max().item()
print("max_abs_err", err)
# also check column halves
print("col0-127 err", (got[:, :128] - ref[:, :128]).abs().max().item())
print("col128-255 err", (got[:, 128:256] - ref[:, 128:256]).abs().max().item())
