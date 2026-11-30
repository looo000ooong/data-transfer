import sys, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p12-develop")
from topk_clean import topk_tl
torch.manual_seed(0)
x=torch.randn(1024,16384,device="npu")
topk_tl(x,512); torch.npu.synchronize()
topk_tl(x,512); torch.npu.synchronize()
print("done")
