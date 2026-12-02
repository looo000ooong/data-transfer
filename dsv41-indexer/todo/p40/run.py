"""Generate and validate the p39 fusion with explicit cross-iteration scheduling."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[2]
SOURCES = PROJECT / "runs/p39-develop/sources"
ALL_CASES = [f"P{i}" for i in range(1, 9)]


def prepare(out):
    src = out / "sources"
    src.mkdir(parents=True)
    for name in ("B_fix", "C_fix"):
        text = (SOURCES / f"{name}.py").read_text(encoding="utf-8")
        (src / f"{name}.py").write_text(text, encoding="utf-8")
    old = "for slot in T.Pipelined(2, num_stages=2):"
    assert text.count(old) == 1
    offset = text.replace(old, 'for slot in T.Pipelined(2, num_stages=2, annotations={"enable_offset": True}):')
    compile(offset, "C_offset.py", "exec")
    (src / "C_offset.py").write_text(offset, encoding="utf-8")
    return src


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=ALL_CASES, default=ALL_CASES)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--reuse-source", action="store_true")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    out = args.out.resolve()
    src = out / "sources"
    if not args.reuse_source:
        if src.exists():
            parser.error("use --reuse-source or choose a fresh --out")
        prepare(out)
    if args.prepare_only:
        print(src)
        return 0
    logs = Path(tempfile.mkdtemp(prefix="run-", dir=out))
    results = []
    for case in args.cases:
        log = logs / f"{case}.log"
        print(log, flush=True)
        command = [sys.executable, Path(__file__).with_name("validate.py"), str(src), case]
        env = dict(os.environ, PYTHONUNBUFFERED="1", TILELANG_CACHE_DIR=str(out / "cache"))
        with log.open("w", encoding="utf-8") as stream:
            try:
                proc = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                      timeout=args.timeout)
                status = "pass" if proc.returncode == 0 else f"exit {proc.returncode}"
            except subprocess.TimeoutExpired:
                status = "timeout"
        results.append(dict(case=case, status=status, log=log.name))
        (logs / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return int(any(record["status"] != "pass" for record in results))


if __name__ == "__main__":
    raise SystemExit(main())
