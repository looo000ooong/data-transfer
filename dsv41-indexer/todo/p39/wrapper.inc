
_split_single = indexer_fwd_v41_topk
_split_batch = indexer_fwd_v41_topk_batched


def _paired(q, k, weights, lengths):
    batch, rows, heads, dim = q.shape
    m, n = batch * rows, k.shape[1]
    vis = lengths.reshape(m).to(torch.int32).contiguous()
    packed = vis[:, None].expand(m, 64).contiguous()
    scratch = torch.empty((m, n), device=q.device, dtype=torch.float32)
    ix = torch.empty((m, 512), device=q.device, dtype=torch.int32)
    val = torch.empty_like(ix, dtype=torch.float32)
    _fused_kernel(m, n, 512, cap=2048, rows_per_batch=rows)(
        q.reshape(m * heads, dim), k.reshape(batch*n, dim), weights.reshape(m, heads),
        vis, packed, scratch, ix, val)
    return ix.reshape(batch, rows, 512), val.reshape(batch, rows, 512)


def indexer_fwd_v41_topk_batched(q, k, weights, lengths, topk=512, apply_mask=True, offset=0):
    if (apply_mask and offset == 0 and topk == 512 and k.shape[1] == 2048
            and q.shape[1] in (2048, 4096)):
        return _paired(q, k, weights, lengths)
    return _split_batch(q, k, weights, lengths, topk, apply_mask, offset)


def indexer_fwd_v41_topk(q, k, weights, compress_lens, topk=512, apply_mask=True, offset=0):
    if (apply_mask and offset == 0 and topk == 512 and k.shape[0] == 2048
            and q.shape[0] in (2048, 4096) and torch.is_tensor(compress_lens)):
        ix, val = _paired(q[None], k[None], weights[None], compress_lens)
        return ix[0], val[0]
    return _split_single(q, k, weights, compress_lens, topk, apply_mask, offset)
