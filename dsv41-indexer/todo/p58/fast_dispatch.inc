

@functools.lru_cache(maxsize=16)
def _decode_handles(batch, device):
    # The device is part of the compiled-handle key. No tensors are cached.
    score = _score_kernel_small(H, D, BLK_N_SMALL, NUM_BLOCKS, 1, 1, batch)
    select = _topk_kernel(batch, 2048, 512, 56, CAP, NL, 512, 0)
    return score, select


def _decode_fast_inputs(q, keys, weights, lengths):
    return (
        torch.is_tensor(lengths) and lengths.dtype == torch.int32
        and q.is_contiguous() and keys.is_contiguous()
        and weights.is_contiguous() and lengths.is_contiguous()
        and q.dtype == torch.bfloat16 and keys.dtype == torch.bfloat16
        and weights.dtype == torch.float32
        and q.device == keys.device == weights.device == lengths.device
    )


def _decode_fast(q, keys, weights, lengths, batch):
    score, select = _decode_handles(batch, q.device)
    logits = torch.empty((batch, 2048), dtype=torch.float32, device=q.device)
    indices = torch.empty((batch, 512), dtype=torch.int32, device=q.device)
    values = torch.empty_like(indices, dtype=torch.float32)
    score(q.view(batch, H, D), keys.view(batch * 2048, D),
          weights.view(batch, H), logits.view(-1))
    select(logits, indices, values, lengths.view(batch))
    return indices, values


_decode_original_single = indexer_fwd_v41_topk
_decode_original_batched = indexer_fwd_v41_topk_batched


def indexer_fwd_v41_topk(q, k, weights, compress_lens, topk=512, apply_mask=True, offset=0):
    if (apply_mask and offset == 0 and topk == 512
            and tuple(q.shape) == (1, H, D) and tuple(k.shape) == (2048, D)
            and tuple(weights.shape) == (1, H)
            and _decode_fast_inputs(q, k, weights, compress_lens)
            and compress_lens.numel() == 1):
        return _decode_fast(q, k, weights, compress_lens, 1)
    return _decode_original_single(q, k, weights, compress_lens, topk, apply_mask, offset)


def indexer_fwd_v41_topk_batched(q, k, weights, lengths, topk=512, apply_mask=True, offset=0):
    if (apply_mask and offset == 0 and topk == 512
            and tuple(q.shape) == (16, 1, H, D) and tuple(k.shape) == (16, 2048, D)
            and tuple(weights.shape) == (16, 1, H)
            and _decode_fast_inputs(q, k, weights, lengths)
            and lengths.numel() == 16):
        indices, values = _decode_fast(q, k, weights, lengths, 16)
        return indices.view(16, 1, 512), values.view(16, 1, 512)
    return _decode_original_batched(q, k, weights, lengths, topk, apply_mask, offset)
