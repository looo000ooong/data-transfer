"""Single hot kernel invocation for an external msprof/NPUSim capture."""
import argparse
from pathlib import Path
import sys

from build import ROOT

sys.path.insert(0, str(ROOT / "todo/p37"))
import probe
import torch

p = argparse.ArgumentParser()
p.add_argument("module", type=Path)
p.add_argument("--case", choices=["P2", "P3"], default="P2")
args = p.parse_args()
mod = probe.load(args.module, args.module.stem)
b, s, ratio, _ = probe.CASES[args.case]
m = b * s
torch.manual_seed(39)
q = torch.randn(m * 32, 128, device="npu", dtype=torch.bfloat16)
k = torch.randn(b * 2048, 128, device="npu", dtype=torch.bfloat16)
w = torch.rand(m, 32, device="npu")
cl = ((torch.arange(1, s+1, dtype=torch.int32) // ratio).repeat(b)).npu()
packed = cl[:, None].expand(m, 64).contiguous()
scratch = torch.empty(m, 2048, device="npu")
ix = torch.empty(m, 512, device="npu", dtype=torch.int32)
val = torch.empty(m, 512, device="npu")
kernel = mod._fused_kernel(m, 2048, 512, cap=2048, rows_per_batch=s)
torch.npu.synchronize()
kernel(q, k, w, cl, packed, scratch, ix, val)
torch.npu.synchronize()
