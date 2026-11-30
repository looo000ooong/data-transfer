"""DeepSeek-V4.1 indexer forward (bf16) for Ascend 950.

Adapted from tilelang-mlir-ascend/examples/indexer/indexer_fwd.py (3.2, npuir):
same algorithm (sum_h relu(q.k) * w, then mask), but bf16, V4.1 interface
(compress_lens), and the tile-ai/tilelang main Ascend API (1-D grid, L1/L0 +
dual_copy, SimtVF epilogue).

Host contract:
    q: [m, 32, 128] bf16      (already fp4-fake-quantized by the caller)
    k: [n, 128] bf16
    weights: [m, 32] fp32     (weights_proj(x) * softmax_scale * h**-0.5)
    compress_lens: [m] int32  (or a python int for decode)
    logits: [m, n] fp32, -inf where j >= compress_lens[i]
"""
import torch
import tilelang
import tilelang.ascend.language as T

H = 32
D = 128
BLK_N = 128
NUM_BLOCKS = 32


@tilelang.jit(target="ascend")
def _score_kernel(h: int = H, d: int = D, blk_n: int = BLK_N, num_blocks: int = NUM_BLOCKS):
    m = T.symbolic("m")
    n = T.symbolic("n")

    @T.prim_func
    def main(
        q: T.Tensor((m, h, d), "bfloat16"),
        k: T.Tensor((n, d), "bfloat16"),
        w: T.Tensor((m, h), "float32"),
        o: T.Tensor((m * n,), "float32"),
    ):
        nt = n // blk_n
        with T.Kernel(num_blocks) as bx:
            for tile in T.Persistent([m * nt], num_blocks, bx):
                im = tile // nt
                i1n = tile % nt
                k_l1 = T.alloc_l1((blk_n, d), "bfloat16")
                q_l1 = T.alloc_l1((h, d), "bfloat16")
                acc = T.alloc_l0c((blk_n, h), "float32")
                logits_ub = T.alloc_shared((blk_n // 2, h), "float32")
                w_ub = T.alloc_shared((h,), "float32")
                out_ub = T.alloc_shared((blk_n // 2,), "float32")

                T.copy(k[i1n * blk_n, 0], k_l1)
                T.copy(q[im, 0, 0], q_l1)
                T.copy(w[im, 0], w_ub)
                T.gemm(k_l1, q_l1, acc, transpose_B=True, clear_accum=True)
                T.dual_copy(acc, logits_ub)
                with T.SimtVF(threads=blk_n // 2):
                    for i in T.Parallel(blk_n // 2):
                        out_ub[i] = 0.0
                        for j in T.serial(h):
                            out_ub[i] += T.max(logits_ub[i, j], 0) * w_ub[j]
                base = im * n + i1n * blk_n
                T.dual_copy(out_ub, o[base : base + blk_n])

    return main


@tilelang.jit(target="ascend")
def _mask_kernel(blk: int = 4096, num_blocks: int = NUM_BLOCKS):
    m = T.symbolic("m")
    n = T.symbolic("n")

    @T.prim_func
    def main(
        o: T.Tensor((m, n), "float32"),
        cl: T.Tensor((m,), "int32"),
    ):
        total = T.ceildiv(m * n, blk)
        with T.Kernel(num_blocks) as bx:
            for tile in T.Persistent([total], num_blocks, bx):
                base = tile * blk
                with T.SimtVF(threads=256):
                    for i in T.Parallel(blk):
                        idx = base + i
                        if idx < m * n:
                            row = idx // n
                            col = idx % n
                            if col >= cl[row]:
                                o[row, col] = -T.infinity("float32")

    return main


def indexer_fwd_v41(q, k, weights, compress_lens, apply_mask=True):
    """q [m,h,d] bf16, k [n,d] bf16, weights [m,h] fp32, compress_lens [m] int32 or int."""
    m, h, d = q.shape
    n = k.shape[0]
    assert h == H and d == D, (h, d)
    assert n % BLK_N == 0, n
    logits = torch.empty((m, n), device=q.device, dtype=torch.float32)
    _score_kernel(h, d, BLK_N, NUM_BLOCKS)(q.contiguous(), k.contiguous(), weights.contiguous(), logits.reshape(-1))
    if apply_mask:
        if not torch.is_tensor(compress_lens):
            compress_lens = torch.full((m,), int(compress_lens), device=q.device, dtype=torch.int32)
        _mask_kernel(4096, NUM_BLOCKS)(logits, compress_lens.contiguous())
    return logits
