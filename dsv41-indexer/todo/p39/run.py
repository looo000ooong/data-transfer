"""Run the p39 CV scheduling experiment in isolated Linux processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from build import ROOT, build


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="+", choices=["B", "C"], default=["B", "C"])
    parser.add_argument("--reuse-source", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    out = args.out.resolve()
    src = out / "sources"
    if not args.reuse_source:
        if src.exists():
            parser.error("use --reuse-source or a fresh output directory")
        build(src)
    if args.prepare_only:
        return 0
    import tempfile
    logs = Path(tempfile.mkdtemp(prefix="run-", dir=out))
    results = []
    for name in args.only:
        for i in range(1, 9):
            case = f"P{i}"
            log = logs / f"{name}-{case}.txt"
            print(log, flush=True)
            command = [sys.executable, ROOT / "todo/p38/e2e.py", "--baseline", src / "A.py",
                       "--candidate", src / f"{name}.py", "--cases", case]
            with log.open("w", encoding="utf8") as stream:
                try:
                    proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                          env=dict(os.environ, TILELANG_CACHE_DIR=str(out/"cache"/name),
                                                   PYTHONUNBUFFERED="1"), timeout=args.timeout)
                    status = "pass" if proc.returncode == 0 else f"exit {proc.returncode}"
                except subprocess.TimeoutExpired:
                    status = "timeout"
            results.append(dict(variant=name, case=case, status=status, log=log.name,
                                path="fused" if i in (2, 3) else "mixed"))
            (logs/"summary.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    return int(any(r["status"] != "pass" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
