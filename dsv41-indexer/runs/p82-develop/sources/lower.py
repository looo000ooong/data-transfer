"""Export the P4 candidate's ASC without opening an NPU device."""

import argparse
from pathlib import Path

import tilelang

from p82_decode import p4_kernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    artifact = tilelang.lower(p4_kernel(), target="ascend")
    args.output.write_text(artifact.kernel_source, encoding="utf-8")


if __name__ == "__main__":
    main()
