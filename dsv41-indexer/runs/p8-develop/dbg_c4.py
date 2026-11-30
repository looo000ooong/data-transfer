import sys, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p8-develop")
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from variant_c4 import indexer_c4
from reference import v41_indexer_score
torch.manual_seed(0)
m,n=16,2048
q=torch.randn(m,32,128,device="npu",dtype=torch.bfloat16)
k=torch.randn(n,128,device="npu",dtype=torch.bfloat16)
w=torch.rand(m,32,device="npu",dtype=torch.float32)
cl=torch.full((m,),n,device="npu",dtype=torch.int32)
out=indexer_c4(q,k,w,cl); ref=v41_indexer_score(q,k,w,cl); torch.npu.synchronize()
o=out.cpu(); r=ref.cpu()
print("row0 out:", o[0,:8].tolist())
print("row0 ref:", r[0,:8].tolist())
print("row0 out 252:260:", o[0,252:260].tolist())
print("row0 ref 252:260:", r[0,252:260].tolist())
print("row0 out 256:264:", o[0,256:264].tolist())
print("row0 ref 256:264:", r[0,256:264].tolist())
print("row0 out 508:512:", o[0,508:512].tolist())
print("row0 ref 508:512:", r[0,508:512].tolist())
d=(o-r).abs()
print("err per 512-block row0:", [round(d[0,i*512:(i+1)*512].max().item(),3) for i in range(4)])
print("frac wrong:", (d>1e-2).float().mean().item())
