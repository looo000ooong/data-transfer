

@functools.lru_cache(maxsize=16)
def _long_decode_handles(device):
    # Device participates in the cache key; buffers are allocated per call.
    score = _score_kernel_small(H, D, BLK_N_SMALL, NUM_BLOCKS, 1, 1, 1)
    select = _topk_kernel(1, 32768, 512, 56, CAP, NL, 512, 0)
    return score, select


_long_decode_original = indexer_fwd_v41_topk


def indexer_fwd_v41_topk(q, k, weights, compress_lens, topk=512, apply_mask=True, offset=0):
    if (apply_mask and offset == 0 and topk == 512
            and tuple(q.shape) == (1, H, D) and tuple(k.shape) == (32768, D)
            and tuple(weights.shape) == (1, H)
            and _decode_fast_inputs(q, k, weights, compress_lens)
            and compress_lens.numel() == 1):
        score, select = _long_decode_handles(q.device)
        logits = torch.empty((1, 32768), dtype=torch.float32, device=q.device)
        indices = torch.empty((1, 512), dtype=torch.int32, device=q.device)
        values = torch.empty_like(indices, dtype=torch.float32)
        score(q, k, weights, logits.view(-1))
        select(logits, indices, values, compress_lens.view(1))
        return indices, values
    return _long_decode_original(q, k, weights, compress_lens, topk, apply_mask, offset)
