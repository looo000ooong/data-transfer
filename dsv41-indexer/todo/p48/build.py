"""Generate P1 fusion using live lengths directly."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    source = (ROOT / "runs/p47-develop/sources/p1_identity.py").read_text(encoding="utf-8")
    start = source.index("def _p1_identity_kernel(")
    control = source
    candidate = source[start:]
    for old, new in (
        ('        cl_pack: T.Tensor((m, 8), "int32"),\n', ''),
        ('length_pair = T.alloc_shared((1, 8), "int32")', 'length_pair = T.alloc_shared((1,), "int32")'),
        ('T.dual_copy(cl_pack[row:row+qg, 0:8], length_pair)', 'T.dual_copy(cl[row:row+qg], length_pair)'),
        ('length_pair[0, 0]', 'length_pair[0]'),
        ('        packed = vis[:, None].expand(512, 8).contiguous()\n', ''),
        ('weights.contiguous(), vis, packed, idx, val)', 'weights.contiguous(), vis, idx, val)'),
    ):
        assert candidate.count(old) == 1, old
        candidate = candidate.replace(old, new)
    out.mkdir(parents=True)
    for name, code in (("p1_identity", control), ("p1_live_lengths", source[:start] + candidate)):
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
