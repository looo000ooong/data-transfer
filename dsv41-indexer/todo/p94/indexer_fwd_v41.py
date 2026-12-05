"""Public p92 long decode with bounded, stream-local scratch reuse."""

import functools
import importlib.util
from pathlib import Path

import tilelang
import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


p92 = load(HERE.parent / "p92/indexer_fwd_v41.py", "p94_uncached_entry")
baseline = p92.baseline
p80 = p92.new_fusion.p80
indexer_fwd_v41 = baseline.indexer_fwd_v41
indexer_fwd_v41_batched = baseline.indexer_fwd_v41_batched
indexer_fwd_v41_topk_batched = baseline.indexer_fwd_v41_topk_batched
prepare_short_decode = baseline.prepare_short_decode


@functools.lru_cache(maxsize=16)
def launch(device):
    source = PROJECT / "runs/p92-develop/sources/p92_long_radix8.py"
    kernel = load(source, "p94_p92_kernel").long_kernel()
    return tilelang.compile(kernel, target="ascend")


p92.new_fusion.launch = launch


def allocate_workspace(device):
    arena = torch.empty(32768 + 2 * 4096, device=device, dtype=torch.float32)
    scores = arena[:32768]
    ids = arena[32768:36864].view(torch.int32).view(8, 512)
    vals = arena[36864:].view(8, 512)
    return scores, scores, ids, vals, ids.view(1, 4096), vals.view(1, 4096)


@functools.lru_cache(maxsize=32)
def workspace(device, stream_id):
    # Allocate and consume on the same stream, including after LRU eviction.
    return allocate_workspace(device)


def _topk(q, k, weights, lengths, topk, apply_mask, offset, reuse):
    if (apply_mask and offset == 0 and topk == 512
            and tuple(q.shape) == (1, 32, 128) and tuple(k.shape) == (32768, 128)
            and tuple(weights.shape) == (1, 32)
            and p80._decode_fast_inputs(q, k, weights, lengths) and lengths.numel() == 1):
        device = q.device
        if reuse:
            if device.index != torch.npu.current_device() or torch.npu.is_current_stream_capturing():
                return p92.indexer_fwd_v41_topk(q, k, weights, lengths, topk, apply_mask, offset)
            stream = torch.npu.current_stream(device)
            scratch = workspace(device, stream.stream_id)
        else:
            scratch = allocate_workspace(device)
        indices = torch.empty((1, 512), device=device, dtype=torch.int32)
        values = torch.empty_like(indices, dtype=torch.float32)
        launch(device)(q.view(32, 128), k, weights.view(32), lengths.view(1), *scratch, indices, values)
        return indices, values
    return baseline.indexer_fwd_v41_topk(q, k, weights, lengths, topk, apply_mask, offset)


def indexer_fwd_v41_topk(q, k, weights, lengths, topk=512, apply_mask=True, offset=0):
    return _topk(q, k, weights, lengths, topk, apply_mask, offset, reuse=True)


def arena_topk(q, k, weights, lengths, topk=512, apply_mask=True, offset=0):
    return _topk(q, k, weights, lengths, topk, apply_mask, offset, reuse=False)
