"""V4.1 indexer score reference: fp4 fake-quant + sum_h relu(q.k) * w + compress_lens mask."""
import torch

FP4_LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def fp4_fake_quant(x, block=32):
    """FP4(E2M1) with E8M0 per-block scales, dequantized back to x.dtype.
    Mirrors tilelang fp4_quant_kernel(..., scale_dtype=FE8M0, inplace=True)."""
    dtype = x.dtype
    xf = x.float()
    shape = xf.shape
    g = xf.reshape(-1, shape[-1] // block, block)
    amax = g.abs().amax(-1, keepdim=True).clamp(min=6.0 * (2.0 ** -126))
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 6.0)))
    q = (g / scale).clamp(-6.0, 6.0)
    levels = torch.tensor(FP4_LEVELS, device=x.device, dtype=torch.float32)
    idx = (q.abs().unsqueeze(-1) - levels).abs().argmin(-1)
    q = torch.sign(q) * levels[idx]
    return (q * scale).reshape(shape).to(dtype)


def ref_score(q, k, weights, compress_lens, chunk_elems=32_000_000):
    """q [m,h,d] bf16, k [n,d] bf16, weights [m,h] fp32, compress_lens [m] or scalar int."""
    m, h, d = q.shape
    n = k.shape[0]
    out = torch.empty(m, n, device=q.device, dtype=torch.float32)
    chunk = max(1, chunk_elems // (h * n))
    kf = k.float()
    for i in range(0, m, chunk):
        qc = q[i:i + chunk].float()
        s = torch.einsum("chd,nd->chn", qc, kf)
        out[i:i + chunk] = (s.relu() * weights[i:i + chunk].unsqueeze(-1)).sum(1)
    idx = torch.arange(n, device=q.device)
    if torch.is_tensor(compress_lens) and compress_lens.numel() > 1:
        mask = idx.unsqueeze(0) < compress_lens.to(q.device).unsqueeze(1)
    else:
        cl = int(compress_lens) if not torch.is_tensor(compress_lens) else int(compress_lens.item())
        mask = idx < cl
    return out.masked_fill(~mask, float("-inf"))


def v41_indexer_score(q, k, weights, compress_lens):
    """Full host path: fake-quant q/k, then score."""
    return ref_score(fp4_fake_quant(q), fp4_fake_quant(k), weights, compress_lens)
