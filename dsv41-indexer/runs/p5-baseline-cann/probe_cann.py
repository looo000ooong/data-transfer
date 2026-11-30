import torch, torch_npu
import cann_ops_transformer as c

B, S, H, D, TOPK = 1, 128, 32, 128, 512
q = torch.randn(B, S, H, D, device="npu", dtype=torch.bfloat16)
k = torch.randn(B, S, 1, D, device="npu", dtype=torch.bfloat16)
w = torch.rand(B, S, H, device="npu", dtype=torch.float32)
md = c.lightning_indexer_metadata(
    H, 1, D, TOPK, batch_size=B, max_seqlen_q=S, max_seqlen_k=S,
    layout_q="BSND", layout_k="BSND", mask_mode=3, cmp_ratio=1)
print("metadata", md.shape, md.dtype)
out = c.lightning_indexer(
    q, k, w, TOPK, metadata=md, max_seqlen_q=S,
    layout_q="BSND", layout_k="BSND", mask_mode=3, cmp_ratio=1, return_value=1)
print("out type", type(out), "len", len(out))
for i, t in enumerate(out):
    print(i, tuple(t.shape), t.dtype)
torch.npu.synchronize()
print("PROBE_OK")
