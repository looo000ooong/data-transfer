"""Build an isolated P2/P3 lengths-packing comparison."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    source = (ROOT / "runs/p43-develop/sources/hybrid.py").read_text(encoding="utf-8")
    compact = source
    for old, new in (
        ('cl_pack: T.Tensor((m, 64)', 'cl_pack: T.Tensor((m, 8)'),
        ('length_pair = T.alloc_shared((1, 64)', 'length_pair = T.alloc_shared((1, 8)'),
        ('cl_pack[row:row+2, 0:64]', 'cl_pack[row:row+2, 0:8]'),
        ('vis[:, None].expand(m, 64)', 'vis[:, None].expand(m, 8)'),
    ):
        assert compact.count(old) == 1, old
        compact = compact.replace(old, new)
    out.mkdir(parents=True)
    for name, code in (("hybrid", source), ("compact_lengths", compact)):
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
