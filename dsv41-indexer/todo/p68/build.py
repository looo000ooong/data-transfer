"""Build a P3 K prefetch probe with a producer-first loop and explicit slots."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(out):
    archive = ROOT / "runs/p67-develop/sources"
    control = (archive / "p64_pair_wave_reverse.py").read_text(encoding="utf-8")
    offset = (archive / "p67_k_offset.py").read_text(encoding="utf-8")
    start = offset.index('                    for kt in T.Pipelined(nt, num_stages=2, annotations={"enable_offset": True}):')
    stop = offset.index('                    T.ascend_pipe_barrier("PIPE_ALL")', start)
    loop = offset[start:stop].splitlines(keepends=True)
    consume = loop.index("                        with T.Stage(1):\n")
    if loop[1] != "                        with T.Stage(0):\n" or consume != 5:
        raise ValueError("unexpected p67 producer/consumer loop")
    producer = "".join(loop[2:consume]).replace("kt", "tick")
    producer = producer.replace("if tick * blk_n <", "if tick < nt and tick * blk_n <")
    candidate_loop = (
        "                    for tick in T.serial(nt + 1):\n"
        + "".join(line[4:] for line in producer.splitlines(keepends=True))
        + "                        if tick > 0:\n"
        + "                            kt = tick - 1\n"
        + "".join(loop[consume + 1:])
    )
    candidate = offset[:start] + candidate_loop + offset[stop:]
    out.mkdir(parents=True)
    for name, code in (("p64_pair_wave_reverse", control),
                       ("p68_producer_first", candidate)):
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
