import sys, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from indexer_fwd_v41 import indexer_fwd_v41, indexer_fwd_v41_topk
from reference import ref_score, fp4_fake_quant
for name,m,n in [("pre-16-4k",16,4096),("pre-128-8k",128,8192),("pre-1024-16k",1024,16384)]:
    torch.manual_seed(0)
    q=fp4_fake_quant(torch.randn(m,32,128,dtype=torch.bfloat16)).npu()
    k=fp4_fake_quant(torch.randn(n,128,dtype=torch.bfloat16)).npu()
    w=torch.rand(m,32).float().npu()
    cl=torch.full((m,),n,device="npu",dtype=torch.int32)
    idx,val=indexer_fwd_v41_topk(q,k,w,cl,512)
    logits=indexer_fwd_v41(q,k,w,cl)
    mv,mi=torch.topk(logits,512,dim=-1)
    ref=ref_score(q,k,w,cl); rv,ri=torch.topk(ref,512,dim=-1)
    torch.npu.synchronize()
    self_ok=bool((idx.cpu()==mi.cpu()).all()) and float((val-mv).abs().max())==0.0
    frac=float((idx.cpu()!=ri.cpu()).float().mean())
    # value gap at the boundary: 512th vs 513th of the reference
    gap=float((rv[:,-1]-torch.topk(ref,513,dim=-1).values[:,-1]).abs().max())
    print(f"{name} self_consistent={self_ok} idx_mismatch_frac={frac:.4f} boundary_gap={gap:.4f} val_err={(val.cpu()-rv.cpu()).abs().max().item():.2e}")
