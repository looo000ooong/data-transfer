import sys, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0,"/tmp/p12")
from indexer_fwd_v41 import indexer_fwd_v41
from reference import fp4_fake_quant
from topk_clean import topk_tl
# 1) abs randn cases
print("== abs randn ==")
for (m,n) in [(1,4096),(8,4096),(1,16384),(4,16384),(2,32768),(1,65536)]:
    torch.manual_seed(0); lc=torch.randn(m,n).abs().npu()
    iv,vv=topk_tl(lc,512); torch.npu.synchronize()
    ev,ei=torch.topk(lc.cpu(),512,dim=1)
    ok=all(set(iv.cpu()[r].tolist())==set(ei[r].tolist()) for r in range(m))
    sv=torch.sort(vv.cpu(),dim=1,descending=True)[0]
    print(f"  [{m},{n}] set_ok {ok} valdiff {(sv-ev).abs().max().item():.2e}")
# 2) score logits cases
print("== score logits ==")
for name,m,n in [("pre-512-16k",512,16384),("pre-1024-16k",1024,16384)]:
    torch.manual_seed(0)
    q=fp4_fake_quant(torch.randn(m,32,128,dtype=torch.bfloat16)).npu()
    k=fp4_fake_quant(torch.randn(n,128,dtype=torch.bfloat16)).npu()
    w=torch.rand(m,32).float().npu(); cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    lc=indexer_fwd_v41(q,k,w,cl).cpu()
    iv,vv=topk_tl(lc.npu(),512); torch.npu.synchronize()
    ev,ei=torch.topk(lc,512,dim=1)
    bad=[r for r in range(m) if set(iv.cpu()[r].tolist())!=set(ei[r].tolist())]
    sv=torch.sort(vv.cpu(),dim=1,descending=True)[0]
    print(f"  {name} badrows {len(bad)}/{m} valdiff {(sv-ev).abs().max().item():.2e}")
