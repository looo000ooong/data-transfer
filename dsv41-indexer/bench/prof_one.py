import sys, torch, torch_npu
sys.path.insert(0, "/tmp/p12/audit")
import causal as C
H,D=32,128
case=sys.argv[1]; tag=sys.argv[2]
if case=="P2": bsz,rows,n,r,mc,gpc=1,4096,2048,2,128,16
else: bsz,rows,n,r,mc,gpc=4,2048,2048,1,128,8
cr = r if tag=="causal" else 0
torch.manual_seed(0)
q=torch.randn(bsz*rows*H,D,dtype=torch.bfloat16).npu()
k=torch.randn(bsz*n,D,dtype=torch.bfloat16).npu()
w=torch.rand(bsz*rows,H,dtype=torch.float32).npu()
lg=torch.empty((bsz*rows*n,),device="npu",dtype=torch.float32)
fn=C._score_kernel_big(H,D,512,C.NUM_BLOCKS,mc,gpc,2,rows,n,bsz,cr)
fn(q,k,w,lg)
torch.npu.synchronize()
print("launched",case,tag)
