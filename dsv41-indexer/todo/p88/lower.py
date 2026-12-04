"""Export p87 and p88 P3 ASC and check the histogram-derived tie quota."""

import argparse
import importlib.util
from pathlib import Path

from build import NAME, P87


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    audit_path = Path(__file__).resolve().parents[1] / "p87" / "lower.py"
    spec = importlib.util.spec_from_file_location("p87_asc_audit", audit_path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    for name, path, symbol in (
        ("p87", P87, "_resident_prefill_p87"),
        (NAME, args.sources / f"{NAME}.py", "_resident_prefill_p88"),
    ):
        asc = audit.lower(path, symbol)
        (args.out / f"P3-{name}.asc").write_text(asc, encoding="utf-8")
        audit.audit(asc)
        audit.audit_candidate(asc)
        if name == NAME:
            for sid in (0, 1):
                if f"quota_aiv{sid}" not in asc or f"ng_aiv{sid}" in asc:
                    raise SystemExit(f"AIV{sid}: expected histogram quota and no separate count")
        print(f"{name}: ASC audit passed", flush=True)


if __name__ == "__main__":
    main()
