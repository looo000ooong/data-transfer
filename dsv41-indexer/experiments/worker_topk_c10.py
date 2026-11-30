import sys, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0, "/tmp/p12")
import indexer_fwd_v41 as M

m, n = int(sys.argv[1]), int(sys.argv[2])
torch.manual_seed(0)
logits = torch.randn(m, n, dtype=torch.float32).npu()
M.topk_tl(logits, 512)
torch.npu.synchronize()
print("done")
