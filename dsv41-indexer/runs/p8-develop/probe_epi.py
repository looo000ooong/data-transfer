import torch, torch_npu, tilelang
import tilelang.ascend.language as T
VL=64

def make(h, cols, use_vdup):
    nchunk = cols // VL
    @tilelang.jit(target="ascend")
    def k():
        @T.prim_func
        def main(x: T.Tensor((h, cols), "float32"), w: T.Tensor((h,), "float32"), o: T.Tensor((cols,), "float32")):
            with T.Kernel(1):
                x_ub = T.alloc_shared((h, cols), "float32")
                w_ub = T.alloc_shared((h,), "float32")
                o_ub = T.alloc_shared((cols,), "float32")
                T.copy(x, x_ub); T.copy(w, w_ub)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    accv = T.simd.alloc_local((nchunk,), "float32")
                    for c in T.unroll(nchunk):
                        accv[c] = T.simd.vdup(0.0, "float32", full)
                    for j in T.unroll(h):
                        if use_vdup:
                            wv = T.simd.vdup(w_ub[j], "float32", full)
                        for c in T.unroll(nchunk):
                            xr = T.simd.vld(x_ub[j, c*VL])
                            r = T.simd.vrelu(xr, full)
                            if use_vdup:
                                p = T.simd.vmul(r, wv, full)
                            else:
                                p = T.simd.vmuls(r, w_ub[j], full)
                            accv[c] = T.simd.vadd(accv[c], p, full)
                    for c in T.unroll(nchunk):
                        T.simd.vsts(o_ub[c*VL], accv[c], full)
                T.copy(o_ub, o)
        return main
    return k()

for h, cols, vd in [(1,64,False),(1,256,False),(32,64,False),(32,256,False),(32,256,True)]:
    kk = make(h, cols, vd)
    x = torch.randn(h, cols, dtype=torch.float32, device="npu")
    w = torch.rand(h, dtype=torch.float32, device="npu")
    o = torch.zeros(cols, dtype=torch.float32, device="npu")
    kk(x, w, o); torch.npu.synchronize()
    ref = (x.relu() * w[:, None]).sum(0)
    print(f"h={h} cols={cols} vdup={vd} err={(o-ref).abs().max().item():.3e}")
