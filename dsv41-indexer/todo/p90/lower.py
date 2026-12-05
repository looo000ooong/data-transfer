"""Lower p88 and p90 and check the unchanged score and FP32 selection."""

import argparse
import importlib.util
from pathlib import Path

from build import NAME, P88


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    helper = Path(__file__).resolve().parents[1] / "p87" / "lower.py"
    spec = importlib.util.spec_from_file_location("p87_asc_audit", helper)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    for name, path, symbol in (
        ("p88", P88, "_resident_prefill_p88"),
        (NAME, args.sources / f"{NAME}.py", "_resident_prefill_p90"),
    ):
        asc = audit.lower(path, symbol)
        (args.out / f"P3-{name}.asc").write_text(asc, encoding="utf-8")
        audit.audit(asc)
        audit.audit_candidate(asc)
        if not all(f"quota_aiv{sid}" in asc for sid in (0, 1)):
            raise SystemExit(f"{name}: missing histogram-derived quota")
        if name == NAME and not all(f"digit_aiv{sid} < {count};" in asc
                                    for sid in (0, 1) for count in (2, 3)):
            raise SystemExit("Expected two coarse passes and three compact passes per AIV")
        print(f"{name}: ASC audit passed", flush=True)


if __name__ == "__main__":
    main()
