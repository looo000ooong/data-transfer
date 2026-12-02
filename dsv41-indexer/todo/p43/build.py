"""Freeze a repaired split control and a hybrid prefill candidate."""
import argparse
from pathlib import Path
import runpy

PROJECT = Path(__file__).resolve().parents[2]


def build(out):
    base = (PROJECT / "delivery/indexer_fwd_v41.py").read_text(encoding="utf-8")
    q_flat = runpy.run_path(str(PROJECT / "todo/p41/build.py"))["q_flat"]
    repaired = q_flat(base)
    ub = (PROJECT / "runs/p41-develop/sources/m_split_ub.py").read_text(encoding="utf-8")
    tail = ub[ub.index("\nBLK_N = 512\nGPT = 2\n"):]
    tail = tail.replace('and q.shape[1] in (2048, 4096)',
                        'and tuple(q.shape[:2]) in ((1, 4096), (4, 2048))')
    tail = tail.replace('and q.shape[0] in (2048, 4096)', 'and q.shape[0] == 4096')
    out.mkdir(parents=True)
    for name, source in {"q_flat": repaired, "hybrid": repaired + tail}.items():
        compile(source, name, "exec")
        (out / f"{name}.py").write_text(source, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
