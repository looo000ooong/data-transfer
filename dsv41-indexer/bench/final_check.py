import sys, torch, torch_npu
sys.path.insert(0,"/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
import indexer_fwd_v41 as M
H,D=32,128

def ref_topk(lg,cl,k):
    m,n=lg.shape; oi=torch.full((m,k),-1,dtype=torch.int32); ov=torch.full((m,k),float("-inf"))
    for r in range(m):
        c=int(cl[r])
        if c<=0: continue
        kk=min(k,c); idx=torch.sort(torch.topk(lg[r,:c],kk).indices).values
        oi[r,:kk]=idx.to(torch.int32); ov[r,:kk]=lg[r,idx]
    return oi,ov

def chk(tag,lg,cl,k,scan):
    oi,ov=M.topk_tl(lg,k,cl,scan=scan); ri,rv=ref_topk(lg.cpu(),cl.cpu(),k)
    oi=oi.cpu(); ov=ov.cpu(); bad=0
    for r in range(lg.shape[0]):
        if not torch.equal(oi[r],ri[r]): bad+=1
        else:
            m=ri[r]>=0
            if not torch.allclose(ov[r][m],rv[r][m],atol=1e-3): bad+=1
    print(f"  topk[{tag}] scan={scan} bad={bad}/{lg.shape[0]}",flush=True); return bad

torch.manual_seed(3)
b=0
cls=[0,1,2,63,64,65,127,128,129,255,256,257,448,449,511,512,513,1023,2047,2048]
lg=torch.rand(len(cls),2048)*3.0
b+=chk("cl-matrix n=2048",lg.npu(),torch.tensor(cls,dtype=torch.int32).npu(),512,True)
lg2=torch.rand(4096,2048)*3.0; cl2=torch.tensor([(i+1)//2 for i in range(4096)],dtype=torch.int32)
b+=chk("P2",lg2.npu(),cl2.npu(),512,True)
lg3=torch.rand(8192,2048)*3.0; cl3=torch.tensor([((i%2048)+1) for i in range(8192)],dtype=torch.int32)
b+=chk("P3",lg3.npu(),cl3.npu(),512,True)
lg4=torch.rand(512,512)*3.0; cl4=torch.tensor([(i+1)//2 for i in range(512)],dtype=torch.int32)
b+=chk("P1",lg4.npu(),cl4.npu(),256,False)
lg5=torch.rand(16,2048)*3.0; cl5=torch.full((16,),2048,dtype=torch.int32)
b+=chk("P5",lg5.npu(),cl5.npu(),512,False)
lg6=torch.rand(4,32768)*3.0; cl6=torch.tensor([0,1,512,32768],dtype=torch.int32)
b+=chk("n32768",lg6.npu(),cl6.npu(),512,False)
print("TOPK_TOTAL_BAD",b,flush=True)

# end-to-end P2 subset vs ground-truth logits
torch.manual_seed(0); m,n=4096,2048
q=torch.randn(m,H,D,dtype=torch.bfloat16).npu()
k=torch.randn(n,D,dtype=torch.bfloat16).npu()
w=torch.rand(m,H,dtype=torch.float32).npu()
cl=torch.tensor([(i+1)//2 for i in range(m)],dtype=torch.int32).npu()
idx,val=M.indexer_fwd_v41_topk(q,k,w,cl,topk=512)
torch.npu.synchronize()
rows=[0,1,3,500,1000,1500,2000,3000,4000,4095]
qf=q.float(); kf=k.float(); wf=w
bad=0
for r in rows:
    lg=torch.zeros(n,device=q.device)
    for h in range(H):
        lg += torch.relu(qf[r,h]@kf.t())*wf[r,h]
    c=int(cl[r]); lg[c:]=float("-inf")
    kk=min(512,c)
    ti=torch.sort(torch.topk(lg,kk).indices).values
    got=idx[r].cpu()
    if kk>0 and not torch.equal(got[:kk].cpu(),ti.cpu()): bad+=1; print("  e2e bad row",r,"cl",c,flush=True)
    elif kk==0 and int((got>=0).sum())!=0: bad+=1; print("  e2e bad row0",r,flush=True)
print("E2E_P2_BAD",bad,"/",len(rows),flush=True)
