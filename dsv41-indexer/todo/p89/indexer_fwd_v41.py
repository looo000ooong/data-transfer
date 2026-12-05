"""Regression entry point with the measured p88 P3 kernel and current decode."""

import importlib.util
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "todo/p83"))
import p83_decode as baseline

spec = importlib.util.spec_from_file_location(
    "p89_p88_kernel", PROJECT / "runs/p88-develop/sources/p88_hist_quota.py")
p88 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p88)

indexer_fwd_v41 = baseline.indexer_fwd_v41
indexer_fwd_v41_batched = baseline.indexer_fwd_v41_batched
indexer_fwd_v41_topk = baseline.indexer_fwd_v41_topk
prepare_short_decode = baseline.prepare_short_decode


def indexer_fwd_v41_topk_batched(q, k, weights, lengths, topk=512, apply_mask=True, offset=0):
    if (apply_mask and offset == 0 and topk == 512
            and tuple(q.shape) == (4, 2048, 32, 128) and tuple(k.shape) == (4, 2048, 128)
            and tuple(weights.shape) == (4, 2048, 32)):
        return p88._paired(q, k, weights, lengths)
    return baseline.indexer_fwd_v41_topk_batched(q, k, weights, lengths, topk, apply_mask, offset)
