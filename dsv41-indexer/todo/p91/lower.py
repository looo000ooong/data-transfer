"""Emit and verify the two ordered cross-core handoffs in long decode."""

import argparse
import importlib.util
from pathlib import Path

import tilelang


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(args.source.stem, args.source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    asc = tilelang.lower(mod.long_kernel(), target="ascend").kernel_source
    args.output.write_text(asc, encoding="utf-8")
    lines = asc.splitlines()
    score_out = [i for i, line in enumerate(lines) if "asc_copy_ub2gm_align" in line and "scores_w[" in line]
    score_in = [i for i, line in enumerate(lines) if "asc_copy_gm2ub_align" in line and "scores_r[" in line]
    cand_out = [i for i, line in enumerate(lines) if "asc_copy_ub2gm_align" in line and ("cand_iw[" in line or "cand_vw[" in line)]
    cand_in = [i for i, line in enumerate(lines) if "asc_copy_gm2ub_align" in line and ("cand_ir[" in line or "cand_vr[" in line)]
    for flag, writes, reads in ((8, score_out, score_in), (9, cand_out, cand_in)):
        arrivals = [i for i, line in enumerate(lines) if f"asc_sync_inter_arrive(PIPE_MTE3, {flag})" in line]
        waits = [i for i, line in enumerate(lines) if f"asc_sync_inter_wait(PIPE_MTE2, {flag})" in line]
        if not writes or not reads or len(arrivals) != 1 or len(waits) != 1:
            raise SystemExit(f"Missing handoff {flag} instructions")
        arrive, wait = arrivals[0], waits[0]
        if not max(writes) < arrive < wait < min(reads):
            raise SystemExit(f"Invalid handoff {flag} order")
        if "== 0)" not in lines[arrive - 1] or "0 < phase" not in lines[wait - 1]:
            raise SystemExit(f"Handoff {flag} must issue arrival before wait for every AIV")
        print(f"Handoff {flag}: writes {writes}, arrivals {arrivals}, waits {waits}, reads {reads} (zero-based)")


if __name__ == "__main__":
    main()
