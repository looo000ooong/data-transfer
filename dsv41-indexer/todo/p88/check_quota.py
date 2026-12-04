"""Check the last radix bin and its exact FP32 tie quota against a CPU oracle."""

from pathlib import Path
import random
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p87"))
from check_bucket import ordered_key


def check(row, visible, top):
    keys = [ordered_key(x) for x in row[:visible]]
    keys += [ordered_key(float("-inf"))] * (-visible % 64)
    rank = len(keys) - top
    expected = sorted(keys)[rank]
    coarse = sorted(k >> 18 for k in keys)[rank]
    compact = [k for k in keys if k >> 18 == coarse]
    pad = -len(compact) % 64
    local_rank = rank - sum(k >> 18 < coarse for k in keys) + pad
    prefix = coarse
    for shift in (12, 6, 0):
        lo = prefix << 6
        hi = lo + 63
        bins = [0] * 128
        bins[0] += pad
        for key in compact:
            shifted = key >> shift
            slot = 0 if shifted < lo else 127 if shifted > hi else shifted - lo + 1
            bins[slot] += 1
        cum = 0
        for slot, size in enumerate(bins):
            cum += size
            if cum > local_rank:
                break
        assert 1 <= slot <= 64
        prefix = lo + slot - 1
    quota = cum - local_rank
    assert prefix == expected
    assert quota == top - sum(key > expected for key in keys)


def main():
    rng = random.Random(88)
    near = [1 + (i % 128) * 2 ** -20 for i in range(2048)]
    values = (near, [-x for x in near], [0.0, -0.0] * 1024,
              [0.0] * 1024 + near[:1024], [rng.uniform(-9, 9) for _ in near],
              [rng.choice(near) if i % 3 else rng.uniform(-9, 9) for i in range(2048)])
    for row in values:
        for visible in (513, 575, 576, 577, 1023, 1024, 1025, 2047, 2048):
            check(row, visible, 512)
    print("Last-bin FP32 cutoff and exact quota passed")


if __name__ == "__main__":
    main()
