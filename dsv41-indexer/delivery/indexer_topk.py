"""Public entry points for the DeepSeek V4.1 Lightning Indexer.

The implementation is PR #34 (tilelang branch, commit 84c4bab5) vendored
under ``delivery/pr34_indexer``.  It supersedes the earlier p90/p83/p82/p80
combination: the long-decode kernel is ~8.8 us on Ascend950PR versus
~13-15 us for the p90 lineage.
"""

from pr34_indexer import indexer_fwd_v41_topk, indexer_fwd_v41_topk_batched

__all__ = ["indexer_fwd_v41_topk", "indexer_fwd_v41_topk_batched"]
