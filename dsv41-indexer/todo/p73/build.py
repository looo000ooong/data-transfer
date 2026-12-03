"""Build P2/P3 visible-tile loops with and without cross-iteration scheduling."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTROL = "p70_p2_n256_stage3"


def build(out):
    base = (ROOT / f"runs/p71-develop/sources/{CONTROL}.py").read_text(encoding="utf-8")
    loop = "                    for kt in T.Pipelined(nt, num_stages=3 if m == 8192 and rows_per_batch == 2048 else 2):\n"
    guard = "                        if kt * blk_n < T.max(T.max(cl[im0], cl[im0+1]), T.max(cl[im0+2], cl[im0+3])):\n"
    prefix, block = base.split(loop + guard)
    barrier = '                    T.ascend_pipe_barrier("PIPE_ALL")\n'
    body, suffix = block.split(barrier, 1)
    body = "".join(line[4:] if line.strip() else line for line in body.splitlines(keepends=True))
    bounds = (
        '                    group_max = T.alloc_var("int32")\n'
        "                    group_max = T.max(T.max(cl[im0], cl[im0+1]), T.max(cl[im0+2], cl[im0+3]))\n"
        "                    visible_tiles = T.min(nt, T.ceildiv(T.max(0, group_max), blk_n))\n"
    )
    dynamic = loop.replace("T.Pipelined(nt,", "T.Pipelined(visible_tiles,")
    offset = dynamic.replace("else 2):", 'else 2, annotations={"enable_offset": True}):')
    out.mkdir(parents=True, exist_ok=True)
    variants = {
        CONTROL: base,
        "p73_visible_loop": prefix + bounds + dynamic + body + barrier + suffix,
        "p73_visible_offset": prefix + bounds + offset + body + barrier + suffix,
    }
    for name, code in variants.items():
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
