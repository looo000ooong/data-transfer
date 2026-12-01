"""Serial, isolated Ascend experiments. Logs and source files live in --out."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from variants import PIN, PROJECT, VARIANTS, materialize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--timeout", type=int, default=600, help="seconds per stage")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--quick", action="store_true", help="limit end-to-end diagnostics to P2/P3")
    scope.add_argument("--all-cases", action="store_true", help="run all eight end-to-end cases (default)")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--reuse-source", action="store_true", help="run locally edited generated files")
    args = parser.parse_args()
    out = args.out.resolve()
    src = out / "sources"
    if args.reuse_source:
        paths = {name: src / f"{name}.py" for name in ["p37", *args.only]}
    else:
        if src.exists():
            parser.error("sources already exist: use --reuse-source or choose a fresh --out")
        paths = materialize(src)
    if args.prepare_only:
        print(src)
        return 0

    logs = out / time.strftime("run-%Y%m%d-%H%M%S")
    logs.mkdir()
    cases = ["P2", "P3"] if args.quick else [f"P{i}" for i in range(1, 9)]
    records = []
    for name in args.only:
        mode = VARIANTS[name][0]
        path = paths[name]
        common = ["--baseline", str(paths["p37"]), "--candidate", str(path)]
        stages = [(mode, [PROJECT / "todo/p37/probe.py", mode, *common])]
        if mode != "contract":
            stages.append(("e2e", [Path(__file__).with_name("e2e.py"), *common, "--cases", *cases]))
        for stage, command in stages:
            log = logs / f"{name}-{stage}.txt"
            print(f"{name} {stage} -> {log}", flush=True)
            env = dict(os.environ, TILELANG_CACHE_DIR=str(out / "cache" / name), PYTHONUNBUFFERED="1")
            with log.open("w", encoding="utf-8") as stream:
                try:
                    result = subprocess.run([sys.executable, *command], stdout=stream,
                                            stderr=subprocess.STDOUT, env=env, timeout=args.timeout)
                    status = "pass" if result.returncode == 0 else f"exit {result.returncode}"
                except subprocess.TimeoutExpired:
                    status = "timeout"
            records.append(dict(variant=name, stage=stage, status=status, log=log.name, baseline=PIN,
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            (logs / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
            print(status, flush=True)
            if status != "pass":
                break
    return int(any(entry["status"] != "pass" for entry in records))


if __name__ == "__main__":
    raise SystemExit(main())
