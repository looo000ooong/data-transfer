import torch, tilelang
import tilelang.ascend.language as T

def make(M=128, N=128, K=128, mad_k=64):
    @T.prim_func
    def main(A: T.Tensor((M, K), "bfloat16"),
             B: T.Tensor((N, K), "bfloat16"),
             D: T.Tensor((M, N), "float32")):
        with T.Kernel(1) as bx:
            a_l1 = T.alloc_l1((M, K), "bfloat16")
            b_l1 = T.alloc_l1((N, K), "bfloat16")
            a_l0 = T.alloc_l0a((M, mad_k), "bfloat16")
            b_l0 = T.alloc_l0b((N, mad_k), "bfloat16")
            acc = T.alloc_l0c((M, N), "float32")
            T.copy(A, a_l1)
            T.copy(B, b_l1)
            for ks in range(K // mad_k):
                T.copy(a_l1[0:M, ks*mad_k:(ks+1)*mad_k], a_l0[0:M, 0:mad_k])
                T.copy(b_l1[0:N, ks*mad_k:(ks+1)*mad_k], b_l0[0:N, 0:mad_k])
                T.gemm(a_l0[0:M, 0:mad_k], b_l0[0:N, 0:mad_k], acc[0:M, 0:N],
                       transpose_B=True, clear_accum=(ks == 0))
            T.copy(acc, D)
    return main

if __name__ == "__main__":
    M=N=K=128
    kernel = tilelang.compile(make(), target="ascend", out_idx=-1)
    a = torch.randn(M, K, device="npu", dtype=torch.bfloat16)
    b = torch.randn(N, K, device="npu", dtype=torch.bfloat16)
    d = kernel(a, b)
    ref = a.float() @ b.float().T
    torch.npu.synchronize()
    err = (d-ref).abs().max().item()
    print("max_abs", err, "ref_absmax", ref.abs().max().item())
    assert err < 1e-2, err
    print("PROBE_PASSED")
