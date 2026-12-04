"""Use the p84 paired P3 harness for the p87 exact FP32 bucket selector."""

import argparse
from pathlib import Path
import sys

from build import BASE, NAME


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p84"))
import p3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", choices=("p80", NAME, "cann"))
    mode.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    p3.SOURCES = {"p80": BASE, NAME: args.sources / f"{NAME}.py"}
    p3.run(args)


if __name__ == "__main__":
    main()
