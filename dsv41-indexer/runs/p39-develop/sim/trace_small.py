"""Reduced-shape single kernel invocation to expose group g -> g+1 overlap."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, "/home/w00933195/dt_push2/dsv41-indexer/todo/p39")
from build import ROOT
sys.path.insert(0, str(ROOT / "todo/p37"))
import probe
import torch

p = argparse.ArgumentParser()
p.add_argument("module", type=Path)
p.add_argument("--rows", type=int, default=64)
p.add_argument("--blocks", type=int, default=4)
p.add_argument("--n", type=int, default=2048)
p.add_argument("--cl", type=int, default=2048)
args = p.parse_args()
mod = probe.load(args.module, args.module.stem)
m, n = args.rows, args.n
torch.manual_seed(39)
q = torch.randn(m * 32, 128, device="npu", dtype=torch.bfloat16)
k = torch.randn(n, 128, device="npu", dtype=torch.bfloat16)
w = torch.rand(m, 32, device="npu")
cl = torch.full((m,), args.cl, device="npu", dtype=torch.int32)
packed = cl[:, None].expand(m, 64).contiguous()
scratch = torch.empty(m, n, device="npu")
ix = torch.empty(m, 512, device="npu", dtype=torch.int32)
val = torch.empty(m, 512, device="npu")
kernel = mod._fused_kernel(m, n, 512, cap=2048, num_blocks=args.blocks, rows_per_batch=m)
torch.npu.synchronize()
kernel(q, k, w, cl, packed, scratch, ix, val)
torch.npu.synchronize()
print("SMALL_OK", m, n, args.blocks)
