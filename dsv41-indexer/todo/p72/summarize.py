"""Summarize per-core MTE2 traffic, time, and rates from one msprof export."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    return rows


def number(row, key):
    raw = row.get(key, "").strip()
    return None if raw in ("", "NA", "N/A", "-") else float(raw)


def cores(rows):
    result = {}
    for row in rows:
        key = row["block_id"], row["sub_block_id"]
        if key in result:
            raise ValueError(f"duplicate core {key}")
        result[key] = row
    return result


def summarize_group(pipe, memory, cache, prefix, task_us, kb_bytes):
    path = "GM_to_L1" if prefix == "aic" else "GM_to_UB"
    result = []
    for key, row in pipe.items():
        core_us = number(row, f"{prefix}_time(us)")
        if core_us is None or core_us <= 0:
            continue
        mem = memory.get(key)
        if mem is None:
            raise ValueError(f"Memory.csv missing core {key}")
        mem_us = number(mem, f"{prefix}_time(us)")
        if mem_us is None or abs(mem_us - core_us) > max(0.1, 0.02 * core_us):
            raise ValueError(f"Memory/PipeUtilization durations disagree for core {key}")
        active_us = number(row, f"{prefix}_mte2_time(us)")
        transfer_kb = number(mem, f"{path}_datas(KB)")
        transfer = None if transfer_kb is None else round(transfer_kb * kb_bytes)
        instructions = number(mem, f"{prefix}_mte2_instructions")
        result.append(dict(
            block=key[0], sub_block=key[1], core_us=core_us, mte2_us=active_us,
            mte2_active_fraction=None if active_us is None else active_us / core_us,
            bytes=transfer, instructions=instructions,
            bytes_per_instruction=None if transfer is None or not instructions else transfer / instructions,
            active_gbps=None if transfer is None or not active_us else transfer / active_us / 1000,
            tool_active_bw=number(row, f"{prefix}_mte2_active_bw(GB/s)"),
            tool_path_usage_percent=number(mem, f"{path}_bw_usage_rate(%)"),
            tool_main_read_kb=number(mem, "read_main_memory_datas(KB)"),
            tool_l2_read_hit_percent=number(cache.get(key, {}), f"{prefix}_read_hit_rate(%)"),
        ))
    counts = [row["bytes"] for row in result if row["bytes"] is not None]
    complete_bytes = sum(counts) if result and len(counts) == len(result) else None
    medians = {}
    for field in ("core_us", "mte2_us", "mte2_active_fraction", "instructions",
                  "bytes_per_instruction", "active_gbps",
                  "tool_active_bw", "tool_path_usage_percent", "tool_l2_read_hit_percent"):
        values = [row[field] for row in result if row[field] is not None]
        medians[field] = median(values) if values else None
    return dict(path=path, cores=len(result), cores_with_bytes=len(counts), bytes=complete_bytes,
                task_gbps=None if complete_bytes is None else complete_bytes / task_us / 1000,
                median=medians, slowest=sorted(result, key=lambda row: row["core_us"], reverse=True)[:3],
                per_core=result)


def summarize(directory, kb_bytes):
    basic, = read_csv(directory / "OpBasicInfo.csv")
    task_us = float(basic["Task Duration(us)"])
    if task_us <= 0:
        raise ValueError("nonpositive task duration")
    pipe = cores(read_csv(directory / "PipeUtilization.csv"))
    memory = cores(read_csv(directory / "Memory.csv"))
    cache_path = directory / "L2Cache.csv"
    cache = cores(read_csv(cache_path)) if cache_path.exists() else {}
    return dict(kernel=basic["Op Name"], device=basic["Device Id"], task_us=task_us,
                block_dim=basic.get("Block Dim"), mix_block_dim=basic.get("Mix Block Dim"),
                current_freq=basic.get("Current Freq"), kb_bytes=kb_bytes,
                **{prefix: summarize_group(pipe, memory, cache, prefix, task_us, kb_bytes)
                   for prefix in ("aic", "aiv")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="directory with one launch's CSV files")
    parser.add_argument("--kb-bytes", choices=(1000, 1024), type=int, default=1024)
    args = parser.parse_args()
    print(json.dumps(summarize(args.export, args.kb_bytes), indent=2, allow_nan=False))
