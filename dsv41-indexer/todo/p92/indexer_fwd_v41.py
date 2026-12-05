"""The same p91 entry point with a separately compiled p92 kernel."""

import functools
import importlib.util
import os
from pathlib import Path

import tilelang


HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old_fusion = load(HERE.parent / "p91/indexer_fwd_v41.py", "p92_p91_entry")
new_fusion = load(HERE.parent / "p91/indexer_fwd_v41.py", "p92_new_entry")


@functools.lru_cache(maxsize=16)
def launch(device):
    path = Path(os.environ["P92_SOURCE"])
    mod = load(path, path.stem)
    return tilelang.compile(mod.long_kernel(), target="ascend")


new_fusion.launch = launch
baseline = old_fusion.baseline
indexer_fwd_v41 = new_fusion.indexer_fwd_v41
indexer_fwd_v41_batched = new_fusion.indexer_fwd_v41_batched
indexer_fwd_v41_topk = new_fusion.indexer_fwd_v41_topk
indexer_fwd_v41_topk_batched = new_fusion.indexer_fwd_v41_topk_batched
prepare_short_decode = new_fusion.prepare_short_decode
