"""Export the kernels reached by the shipped entry on P1–P8."""

from pathlib import Path
import sys

import tilelang


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "delivery"))
from indexer_topk import _impl


def main(out):
    p83 = _impl.baseline
    p82 = p83.base
    p80 = p82.base
    kernels = {
        "P1": p80._p1_identity_kernel.get_tir(512, 256, 256, blk_n=256, rows_per_batch=512),
        "P2": p80._resident_prefill.get_tir(1, 4096, 2048, 512, 28),
        "P3": _impl.p88._resident_prefill_p90.get_tir(4, 2048, 2048, 512, 28),
        "P4": p82.p4_kernel(),
        "P5": p83.p5_kernel(),
        "P6-P8-score": p80._score_kernel_small.get_tir(p80.H, p80.D, p80.BLK_N_SMALL, p80.NUM_BLOCKS, 1, 1, 1),
        "P6-P8-topk": p80._topk_kernel.get_tir(1, 32768, 512, 56, p80.CAP, p80.NL, 512, 0),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, kernel in kernels.items():
        asc = tilelang.lower(kernel, target="ascend").kernel_source
        (out / f"{name}.asc").write_text(asc, encoding="utf-8")
        print(f"{name}: ASC generated", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
