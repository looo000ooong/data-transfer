"""Apply the p46 aligned lengths packing to the verified p60 base."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    base = (ROOT / "runs/p61-develop/sources/p60_long_decode_fast.py").read_text(encoding="utf-8")
    start = base.index("def _fused_kernel(")
    end = base.index("def indexer_fwd_v41_topk_batched(", start)
    compact = base[start:end]
    for old, new in (
        ('cl_pack: T.Tensor((m, 64), "int32")', 'cl_pack: T.Tensor((m, 8), "int32")'),
        ('length_pair = T.alloc_shared((1, 64), "int32")',
         'length_pair = T.alloc_shared((1, 8), "int32")'),
        ('cl_pack[row:row+2, 0:64]', 'cl_pack[row:row+2, 0:8]'),
        ('vis[:, None].expand(m, 64)', 'vis[:, None].expand(m, 8)'),
    ):
        if compact.count(old) != 1:
            raise ValueError(f"packing source did not match {old!r}")
        compact = compact.replace(old, new)
    candidate = base[:start] + compact + base[end:]
    out.mkdir(parents=True)
    for name, code in (("p60_long_decode_fast", base), ("p62_compact_lengths", candidate)):
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
