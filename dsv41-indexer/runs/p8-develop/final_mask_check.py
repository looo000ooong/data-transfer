import sys, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
from indexer_fwd_v41 import indexer_fwd_v41
from reference import ref_score, fp4_fake_quant
for name,m,n,frac in [("mask-128-8k-half",128,8192,0.5),("mask-512-16k-tail",512,16384,0.99),("mask-16-4k-odd",16,4096,0.37)]:
    torch.manual_seed(1)
    q=fp4_fake_quant(torch.randn(m,32,128,dtype=torch.bfloat16)).npu()
    k=fp4_fake_quant(torch.randn(n,128,dtype=torch.bfloat16)).npu()
    w=torch.rand(m,32).float().npu()
    cl=torch.tensor([max(1,int(n*frac))]*m, device="npu", dtype=torch.int32)
    out=indexer_fwd_v41(q,k,w,cl); ref=ref_score(q,k,w,cl); torch.npu.synchronize()
    idx=torch.arange(n,device="npu").unsqueeze(0)
    vis=idx < cl.unsqueeze(1)
    e=(out[vis]-ref[vis]).abs().max().item()
    ok_mask=bool(torch.isinf(out[~vis]).all().item()) and bool((out[~vis]<0).all().item())
    print(f"{name} visible_err={e:.2e} mask_all_neginf={ok_mask}")
