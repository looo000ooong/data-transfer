import sys, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p8-develop")
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from variant_c4 import indexer_c4
from indexer_fwd_v41 import indexer_fwd_v41
from reference import v41_indexer_score
torch.manual_seed(0)
m,n=16,2048
q=torch.randn(m,32,128,device="npu",dtype=torch.bfloat16)
k=torch.randn(n,128,device="npu",dtype=torch.bfloat16)
w=torch.rand(m,32,device="npu",dtype=torch.float32)
cl=torch.full((m,),n,device="npu",dtype=torch.int32)
a=indexer_c4(q,k,w,cl).clone(); b=indexer_c4(q,k,w,cl).clone()
c=indexer_fwd_v41(q,k,w,cl).clone()
ref=v41_indexer_score(q,k,w,cl); torch.npu.synchronize()
print("c4 vs c4 (determinism):", (a-b).abs().max().item())
print("c4 vs c2:", (a-c).abs().max().item())
print("c2 vs ref:", (c-ref).abs().max().item())
print("c4 vs ref:", (a-ref).abs().max().item())
