import sys, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
import indexer_fwd_v41 as M
H,D=32,128
torch.manual_seed(0)
B,S,C,K=1,2,513,512
q=torch.randn(B,S,H,D,dtype=torch.bfloat16).npu()
k=torch.randn(B,C,D,dtype=torch.bfloat16).npu()
# negative weights -> all valid scores negative
w=(-torch.rand(B,S,H,dtype=torch.float32)).npu()
ln=torch.full((B,S),C,dtype=torch.int32).npu()
for am in (False,True):
    idx,val=M.indexer_fwd_v41_topk_batched(q,k,w,ln,topk=K,apply_mask=am)
    torch.npu.synchronize()
    ii=idx.cpu(); vv=val.cpu()
    valid=ii>=0
    print(f"apply_mask={am}: shape={tuple(ii.shape)} nvalid={int(valid.sum())} max_idx={int(ii.max())} min_valid_idx={int(ii[valid].min()) if valid.any() else -1} padded_selected={int((ii>=C).sum())}",flush=True)
    # scores should be negative; check returned values are <=0 and finite for valid
    print(f"  val range valid: [{float(vv[valid].min()):.3f},{float(vv[valid].max()):.3f}]",flush=True)
# reference count: all C positions visible, K=512 -> top-512 of 513
print("C=513,K=512: expected nvalid=512, all idx<513",flush=True)
