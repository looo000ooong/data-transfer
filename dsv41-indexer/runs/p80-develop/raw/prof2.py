import sys
from pathlib import Path

src = Path(sys.argv[1])
case = sys.argv[2]
name = sys.argv[3]
sys.path.insert(0, "/home/w00933195/dt_push2/dsv41-indexer/todo/p40")
sys.path.insert(0, "/home/w00933195/dt_push2/dsv41-indexer/todo/p37")
sys.path.insert(0, "/home/w00933195/dt_push2/dsv41-indexer/bench")
import probe
import torch
import torch_npu  # noqa
import bench_spec as spec

_, b, s, length, ratio, _ = next(row for row in spec.CASES if row[0] == case)
n = length // ratio
k_count = min(512, n)
q, keys, weights = spec.make_inputs(b, s, n, ratio)
q = spec.fp4_fake_quant(q)
keys = spec.fp4_fake_quant(keys[:, :, 0, :])
lengths = spec.visible_lens(s, n, ratio).repeat(b, 1)
lens = lengths.npu()
mod = probe.load(src / f"{name}.py", name)
fn = lambda: mod.indexer_fwd_v41_topk_batched(q, keys, weights, lens, topk=k_count)
for _ in range(3):
    fn()
torch.npu.synchronize()
fn()
torch.npu.synchronize()
