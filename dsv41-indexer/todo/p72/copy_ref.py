"""Exercise 64 KiB GM-to-L1 transfers with a small Cube consumer."""
import argparse
from pathlib import Path

import tilelang
import tilelang.ascend.language as T

CORES = 28
STEPS = 64
ROWS = 16
COLS = 256
DIM = 128


@tilelang.jit(target="ascend")
def copy_reference(streaming: bool):
    tile_count = CORES * STEPS if streaming else STEPS

    @T.prim_func
    def main(
        q: T.Tensor((ROWS, DIM), "bfloat16"),
        keys: T.Tensor((tile_count * COLS, DIM), "bfloat16"),
        out: T.Tensor((CORES * ROWS, COLS), "float32"),
    ):
        with T.Kernel(CORES) as core:
            q_l1 = T.alloc_l1((ROWS, DIM), "bfloat16")
            acc = T.alloc_l0c((ROWS, COLS), "float32")
            T.copy(q, q_l1)
            for step in T.Pipelined(STEPS, num_stages=2):
                k_l1 = T.alloc_l1((COLS, DIM), "bfloat16")
                tile = core * STEPS + step if streaming else step
                T.copy(keys[tile * COLS, 0], k_l1)
                T.gemm(q_l1, k_l1, acc, transpose_B=True, clear_accum=step == 0)
            T.copy(acc, out[core * ROWS : (core + 1) * ROWS, :])

    return main


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--lower", type=Path)
    args = parser.parse_args()
    if args.lower:
        prim = copy_reference.get_tir(args.streaming)
        args.lower.write_text(tilelang.lower(prim, target="ascend").kernel_source, encoding="utf-8")
        return

    import torch
    import torch_npu

    tile_count = CORES * STEPS if args.streaming else STEPS
    q = torch.ones((ROWS, DIM), dtype=torch.bfloat16, device="npu")
    keys = torch.ones((tile_count * COLS, DIM), dtype=torch.bfloat16, device="npu")
    out = torch.empty((CORES * ROWS, COLS), dtype=torch.float32, device="npu")
    torch.npu.synchronize()
    copy_reference(args.streaming)(q, keys, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full(out.shape, float(STEPS * DIM)), rtol=0, atol=0)


if __name__ == "__main__":
    main()
