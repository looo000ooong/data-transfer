import sys, torch, torch_npu
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
import indexer_fwd_v41 as M
H, D = 32, 128

def mk(B, S, C):
    torch.manual_seed(0)
    q = torch.randn(B, S, H, D, dtype=torch.bfloat16).npu()
    k = torch.randn(B, C, D, dtype=torch.bfloat16).npu() if C else torch.empty(B, 0, D, dtype=torch.bfloat16).npu()
    w = torch.rand(B, S, H, dtype=torch.float32).npu()
    return q, k, w

# 1. invalid slots
q,k,w = mk(1,2,512)
ln = torch.tensor([[1,512]], dtype=torch.int32).npu()
idx,val = M.indexer_fwd_v41_topk_batched(q,k,w,ln,topk=64); torch.npu.synchronize()
r0=idx[0,0].cpu().tolist(); v0=val[0,0].cpu().tolist()
print("valid<K row0 idx[:5]", r0[:5], "neg1", sum(1 for x in r0 if x==-1), "val1", v0[1], flush=True)

# 2. C=0
q,k,w = mk(1,1,0)
ln = torch.tensor([[0]], dtype=torch.int32).npu()
idx,val = M.indexer_fwd_v41_topk_batched(q,k,w,ln,topk=1); torch.npu.synchronize()
print("C=0 shapes", tuple(idx.shape), tuple(val.shape), flush=True)

# 3. K not multiple of 64
for C,K in [(511,511),(513,512),(256,256),(100,100)]:
    q,k,w = mk(1,1,C)
    ln = torch.tensor([[C]], dtype=torch.int32).npu()
    idx,val = M.indexer_fwd_v41_topk_batched(q,k,w,ln,topk=K); torch.npu.synchronize()
    r=idx[0,0].cpu().tolist()
    print(f"C={C} K={K} len={len(r)} head={r[:3]} tail={r[-3:]} uniq={len(set(r))} min={min(r)} max={max(r)}", flush=True)

# 4. offset
q,k,w = mk(1,1,256)
ln = torch.tensor([[256]], dtype=torch.int32).npu()
idx,val = M.indexer_fwd_v41_topk_batched(q,k,w,ln,topk=64,offset=128); torch.npu.synchronize()
r=idx[0,0].cpu().tolist()
print("offset head", r[:3], "tail", r[-3:], "min", min(r), flush=True)

# 5. correctness vs torch for full-valid
C,K=1024,64
q,k,w = mk(1,1,C)
ln = torch.tensor([[C]], dtype=torch.int32).npu()
idx,val = M.indexer_fwd_v41_topk_batched(q,k,w,ln,topk=K)
torch.npu.synchronize()
qf=q[0,0].float(); kf=k[0,0].float(); wf=w[0,0]
lg=(torch.relu(qf@kf.t())*wf[:,None]).sum(0)
tv,ti=torch.topk(lg,K)
si=set(idx[0,0].cpu().tolist())
print("full-valid set match", si==set(ti.cpu().tolist()), flush=True)
