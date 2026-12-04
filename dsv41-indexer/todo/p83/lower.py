"""Export and check the P5 mixed kernel's ASC before any device execution."""

import argparse
from pathlib import Path

import tilelang

from p83_decode import p5_kernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = tilelang.lower(p5_kernel(), target="ascend").kernel_source
    args.output.write_text(source, encoding="utf-8")
    lines = source.splitlines()
    stores = [i for i, s in enumerate(lines) if "asc_copy_ub2gm_align" in s and "scratch_w[" in s]
    loads = [i for i, s in enumerate(lines) if "asc_copy_gm2ub_align" in s and "scratch_r[" in s]
    arrives = [i for i, s in enumerate(lines) if "asc_sync_inter_arrive(PIPE_MTE3, 8)" in s]
    waits = [i for i, s in enumerate(lines) if "asc_sync_inter_wait(PIPE_MTE2, 8)" in s]
    if tuple(map(len, (stores, loads, arrives, waits))) != (2, 2, 2, 2):
        raise SystemExit("Unexpected scratch/flag instruction count. Inspect ASC before launching.")
    if not max(stores) < min(arrives) <= max(arrives) < min(waits) <= max(waits) < min(loads):
        raise SystemExit("Scratch handoff reordered around cross-core synchronization.")
    if not all(", 1, 512," in lines[i] for i in stores) or not all(", 1, 8192," in lines[i] for i in loads):
        raise SystemExit("Unexpected FP32 scratch transfer size.")
    l0b_copies = [s for s in lines if "asc_copy_l12l0b" in s]
    if not l0b_copies or any("((__cb__ bfloat16_t*)key_l0)," not in s for s in l0b_copies):
        raise SystemExit("Unexpected BF16 L0B slot layout.")
    print("ASC verified: one L0B slot and two AIV paths for FP32 scratch handoff.")
    print("One-based write/arrive/wait/read lines:",
          *([line + 1 for line in group] for group in (stores, arrives, waits, loads)))


if __name__ == "__main__":
    main()
