"""P91 long decode candidate with the promoted p90 dispatch as fallback."""

import functools
import importlib.util
import os
from pathlib import Path

import tilelang
import torch


PROJECT = Path(__file__).resolve().parents[2]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


baseline = load(PROJECT / "runs/p90-develop/indexer_fwd_v41.py", "p91_baseline")
p80 = baseline.baseline.base.base
indexer_fwd_v41 = baseline.indexer_fwd_v41
indexer_fwd_v41_batched = baseline.indexer_fwd_v41_batched
indexer_fwd_v41_topk_batched = baseline.indexer_fwd_v41_topk_batched
prepare_short_decode = baseline.prepare_short_decode


@functools.lru_cache(maxsize=16)
def launch(device):
    name = "p91_long_sharded.py"
    source = Path(os.environ.get("P91_SOURCE", Path(__file__).with_name(name)))
    return tilelang.compile(load(source, source.stem).long_kernel(), target="ascend")


def indexer_fwd_v41_topk(q, k, weights, lengths, topk=512, apply_mask=True, offset=0):
    if (apply_mask and offset == 0 and topk == 512
            and tuple(q.shape) == (1, 32, 128) and tuple(k.shape) == (32768, 128)
            and tuple(weights.shape) == (1, 32)
            and p80._decode_fast_inputs(q, k, weights, lengths) and lengths.numel() == 1):
        scratch = torch.empty(32768, device=q.device, dtype=torch.float32)
        cand_ids = torch.empty((8, 512), device=q.device, dtype=torch.int32)
        cand_vals = torch.empty_like(cand_ids, dtype=torch.float32)
        indices = torch.empty((1, 512), device=q.device, dtype=torch.int32)
        values = torch.empty_like(indices, dtype=torch.float32)
        launch(q.device)(q.view(32, 128), k, weights.view(32), lengths.view(1), scratch, scratch,
                         cand_ids, cand_vals, cand_ids.view(1, 4096), cand_vals.view(1, 4096), indices, values)
        return indices, values
    return baseline.indexer_fwd_v41_topk(q, k, weights, lengths, topk, apply_mask, offset)
