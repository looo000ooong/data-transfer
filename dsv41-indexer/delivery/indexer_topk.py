"""Public entry points for the promoted P1–P8 Lightning Indexer."""

import importlib.util
from pathlib import Path


_source = Path(__file__).resolve().parents[1] / "runs/p90-develop/indexer_fwd_v41.py"
_spec = importlib.util.spec_from_file_location("dsv41_indexer_promoted", _source)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)

indexer_fwd_v41_topk = _impl.indexer_fwd_v41_topk
indexer_fwd_v41_topk_batched = _impl.indexer_fwd_v41_topk_batched
