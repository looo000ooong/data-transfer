"""Parse an ``msprof op simulator`` OPPROF directory into pipe timelines.

Usage:
    python parse_trace.py <OPPROF_dir>                  # summary of every core
    python parse_trace.py <OPPROF_dir> --core core0.veccore0
    python parse_trace.py <OPPROF_dir> --core core0.veccore0 --csv core0.csv

The simulator writes one ``trace.json`` per AIV sub-core under
``<OPPROF>/simulator/<core>.veccore<N>/``.  Each file has Chrome-trace
``X`` events whose ``pid`` is mapped to a pipe name (SCALAR, MTE2, MTE3,
V, FIX, CUBE, ...) by the ``process_name`` metadata events.

This script reports, per core:
    * the wall span and the busy time of every pipe,
    * every MTE2/MTE3 event with its timestamp and detail string.

For the fused kernel the useful markers are:
    * 1 KiB MTE3 stores            -> epilogue writing one score tile to o
    * one large MTE2 load of o     -> top-k starting to read the score row
    * VF_SIMT blocks               -> SIMT vector work (epilogue or top-k)
    * asc_sync_subblock_*          -> the AIV0/AIV1 hand-off added by the fix
"""
import argparse
import csv
import json
import os
import sys


def load(path):
    with open(path, "r") as f:
        data = json.load(f)
    names = {}
    for e in data["traceEvents"]:
        if e.get("ph") == "M" and e.get("name") == "process_name":
            names[e["pid"]] = e["args"]["name"]
    return data["traceEvents"], names


def core_dirs(root):
    sim = os.path.join(root, "simulator")
    if not os.path.isdir(sim):
        sys.exit("no simulator/ under %s" % root)
    out = []
    for name in sorted(os.listdir(sim)):
        p = os.path.join(sim, name, "trace.json")
        if os.path.isfile(p):
            out.append((name, p))
    return out


def summarize(name, events, names):
    xs = [e for e in events if e.get("ph") == "X"]
    if not xs:
        return None
    lo = min(e["ts"] for e in xs)
    hi = max(e["ts"] + e.get("dur", 0.0) for e in xs)
    busy = {}
    count = {}
    simt = 0.0
    vf = sorted((e["ts"], e["ts"] + e.get("dur", 0.0))
                for e in xs if e.get("name") == "VF_SIMT")
    if vf:
        cur_lo, cur_hi = vf[0]
        for lo, hi in vf[1:]:
            if lo > cur_hi:
                simt += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
            else:
                cur_hi = max(cur_hi, hi)
        simt += cur_hi - cur_lo
    for e in xs:
        pipe = names.get(e.get("pid"), str(e.get("pid")))
        busy[pipe] = busy.get(pipe, 0.0) + e.get("dur", 0.0)
        count[pipe] = count.get(pipe, 0) + 1
    return {"core": name, "lo": lo, "hi": hi, "span": hi - lo,
            "busy": busy, "count": count, "simt": simt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("opprof")
    ap.add_argument("--core", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--min-span", type=float, default=0.0,
                    help="only print cores whose span exceeds this many us")
    args = ap.parse_args()

    cores = core_dirs(args.opprof)
    if not cores:
        sys.exit("no core trace.json found")

    rows = []
    for name, path in cores:
        events, names = load(path)
        s = summarize(name, events, names)
        if s is None:
            continue
        if s["span"] < args.min_span:
            continue
        rows.append(s)

    rows.sort(key=lambda r: -r["span"])
    print("core                     span(us)   " +
          "  ".join("%-10s" % p for p in ("V", "SIMT", "MTE2", "MTE3", "CUBE", "FIX")))
    for r in rows:
        cells = []
        for p in ("V", "SIMT", "MTE2", "MTE3", "CUBE", "FIX"):
            if p == "SIMT":
                cells.append("%-10.2f" % r["simt"])
            else:
                cells.append("%-10.2f" % r["busy"].get(p, 0.0))
        print("%-24s %9.2f   %s" % (r["core"], r["span"], "  ".join(cells)))

    dump = os.path.join(args.opprof, "dump")
    cube = os.path.join(dump, "core0.cubecore0.instr_popped_log.dump")
    if os.path.isfile(cube):
        size = os.path.getsize(cube)
        print("\ncore0.cubecore0.instr_popped_log.dump = %d bytes%s" %
              (size, "  (EMPTY: AIC was not captured)" if size == 0 else ""))

    if not args.core:
        print("\npass --core <name> to dump that core timeline")
        return

    path = dict(cores)[args.core]
    events, names = load(path)
    xs = [e for e in events if e.get("ph") == "X"]
    xs.sort(key=lambda e: e["ts"])
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ts_us", "dur_us", "pipe", "name", "pc", "detail"])
            for e in xs:
                a = e.get("args", {})
                w.writerow([e["ts"], e.get("dur", 0.0),
                            names.get(e.get("pid"), e.get("pid")),
                            e.get("name"), a.get("pc_addr", ""),
                            a.get("detail", "")])
        print("wrote %s (%d events)" % (args.csv, len(xs)))

    print("\nMTE2/MTE3 events on %s:" % args.core)
    print("%12s %10s %-6s %-28s %s" % ("ts(us)", "dur(us)", "pipe", "name", "detail"))
    for e in xs:
        pipe = names.get(e.get("pid"), str(e.get("pid")))
        if pipe not in ("MTE2", "MTE3"):
            continue
        a = e.get("args", {})
        print("%12.3f %10.3f %-6s %-28s %s" %
              (e["ts"], e.get("dur", 0.0), pipe, e.get("name"),
               a.get("detail", "")[:90]))


if __name__ == "__main__":
    main()
