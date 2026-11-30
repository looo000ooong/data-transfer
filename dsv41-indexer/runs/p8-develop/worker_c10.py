import sys, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p8-develop")
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from variant_c10 import indexer_c10 as indexer_c4
from reference import fp4_fake_quant
m,n=int(sys.argv[1]),int(sys.argv[2])
torch.manual_seed(0)
q=fp4_fake_quant(torch.randn(m,32,128,dtype=torch.bfloat16)).npu()
k=fp4_fake_quant(torch.randn(n,128,dtype=torch.bfloat16)).npu()
w=torch.rand(m,32).float().npu()
cl=torch.full((m,),n,device="npu",dtype=torch.int32)
torch.npu.synchronize()
out=indexer_c4(q,k,w,cl)
torch.npu.synchronize()
print("DONE", out.shape, float(out[0,0]))
