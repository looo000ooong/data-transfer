import sys, torch, torch_npu
sys.path.insert(0,"/tmp/p12")
import probe_gouter4 as P
q=torch.randn(P.M*P.H,P.D,dtype=torch.bfloat16).npu()
k=torch.randn(P.N,P.D,dtype=torch.bfloat16).npu()
w=torch.rand(P.M,P.H,dtype=torch.float32).npu()
o=torch.empty((P.M*P.N,),dtype=torch.float32).npu()
P._k(2,2)(q,k,w,o); torch.npu.synchronize(); print("done")
