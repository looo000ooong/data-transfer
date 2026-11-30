import sys, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from diag2 import score_red, run
from reference import fp4_fake_quant
H,D=32,128
m,n=128,4096
q=fp4_fake_quant(torch.randn(m,H,D,device="npu",dtype=torch.bfloat16))
k=fp4_fake_quant(torch.randn(n,D,device="npu",dtype=torch.bfloat16))
w=torch.rand(m,H,device="npu",dtype=torch.float32)
o=run(128)(q,k,w)
print("ok", o.shape)
