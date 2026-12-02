"""Report per-core time and pipe spread from one msprof export."""
import argparse
import csv
from pathlib import Path
import statistics


def value(row, field):
    raw = row.get(field, "").strip()
    return None if raw in ("", "NA", "N/A", "-") else float(raw)


def summarize(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        if not {"block_id", "sub_block_id"} <= fields:
            raise ValueError(f"unknown per-core CSV schema: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"empty per-core CSV: {path}")
    print(path)
    for prefix, pipes in (("aic", ("cube", "fixpipe", "scalar", "mte2")),
                          ("aiv", ("vec", "scalar", "mte2", "mte3"))):
        total = f"{prefix}_time(us)"
        records = [(value(row, total), row) for row in rows]
        records = [entry for entry in records if entry[0] is not None]
        if not records:
            print(f"{prefix}: no covered rows")
            continue
        records.sort(key=lambda entry: entry[0])
        times = [time for time, _ in records]
        ids = {(row["block_id"], row["sub_block_id"]) for _, row in records}
        if len(ids) != len(records):
            raise ValueError(f"{prefix}: duplicate core rows in {path}")
        print(f"{prefix}: {len(records)} rows; total us min/median/max "
              f"{min(times):.2f}/{statistics.median(times):.2f}/{max(times):.2f}")
        for time, row in records[-3:][::-1]:
            print(f"  {row['block_id']}:{row['sub_block_id']} {time:.2f} us")
        for pipe in pipes:
            samples = [value(row, f"{prefix}_{pipe}_time(us)") for _, row in records]
            samples = [sample for sample in samples if sample is not None]
            if samples:
                print(f"  {pipe}: {len(samples)}/{len(records)} rows; us min/median/max "
                      f"{min(samples):.2f}/{statistics.median(samples):.2f}/{max(samples):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", nargs="+", type=Path)
    for export in parser.parse_args().exports:
        summarize(export)
