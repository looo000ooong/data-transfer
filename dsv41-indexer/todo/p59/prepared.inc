

def prepare_short_decode(q, keys, weights, lengths):
    """Bind a repeated P4/P5 call to stable input tensor storage.

    Callers may update the contents in place and bind again if inputs change
    storage, layout, or shape. Each invocation returns fresh output tensors.
    """
    single = (
        tuple(q.shape) == (1, H, D) and tuple(keys.shape) == (2048, D)
        and tuple(weights.shape) == (1, H)
    )
    batched = (
        tuple(q.shape) == (16, 1, H, D) and tuple(keys.shape) == (16, 2048, D)
        and tuple(weights.shape) == (16, 1, H)
    )
    batch = 1 if single else 16
    if (not (single or batched) or not _decode_fast_inputs(q, keys, weights, lengths)
            or lengths.numel() != batch):
        raise ValueError("prepare_short_decode requires the contiguous P4 or P5 layout")

    device = q.device
    score, select = _decode_handles(batch, device)
    q_arg = q.view(batch, H, D)
    keys_arg = keys.view(batch * 2048, D)
    weights_arg = weights.view(batch, H)
    lengths_arg = lengths.view(batch)
    out_shape = (1, 512) if single else (batch, 1, 512)

    def run():
        logits = torch.empty((batch, 2048), dtype=torch.float32, device=device)
        indices = torch.empty(out_shape, dtype=torch.int32, device=device)
        values = torch.empty_like(indices, dtype=torch.float32)
        score(q_arg, keys_arg, weights_arg, logits.view(-1))
        select(logits, indices.view(batch, 512), values.view(batch, 512), lengths_arg)
        return indices, values

    return run
