"""Check p82's emitted score-to-selection handoff before a device launch."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asc", type=Path)
    args = parser.parse_args()
    lines = args.asc.read_text(encoding="utf-8").splitlines()
    stores = [i for i, s in enumerate(lines) if "asc_copy_ub2gm_align" in s and "scratch_w[" in s]
    loads = [i for i, s in enumerate(lines) if "asc_copy_gm2ub_align" in s and "scratch_r[" in s]
    arrives = [i for i, s in enumerate(lines) if "asc_sync_inter_arrive(PIPE_MTE3, 8)" in s]
    waits = [i for i, s in enumerate(lines) if "asc_sync_inter_wait(PIPE_MTE2, 8)" in s]
    if tuple(map(len, (stores, loads, arrives, waits))) != (2, 1, 2, 2):
        raise SystemExit("Unexpected scratch/flag instruction count. Inspect ASC before launching.")
    if not max(stores) < min(arrives) or not max(waits) < min(loads):
        raise SystemExit("Scratch handoff reordered around cross-core synchronization.")
    if not all(a < w for a, w in zip(arrives, waits)):
        raise SystemExit("Cross-core waits must follow arrival on both AIV branches.")
    print("ASC handoff order verified. Line numbers are one-based.")
    for i in sorted(stores + loads + arrives + waits):
        print(f"{i + 1} {lines[i].strip()}")


if __name__ == "__main__":
    main()
