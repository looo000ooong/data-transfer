"""Check both 7-bit histograms, including merged sentinel edge bins."""

from collections import Counter
from itertools import accumulate
import random


def coarse(keys, rank):
    prefix = 0
    for shift in (25, 18):
        lo = prefix << 7
        hi = lo + 127
        hist = Counter(min(hi, max(lo, key >> shift)) - lo for key in keys)
        ends = accumulate(hist[i] for i in range(128))
        prefix = lo + next(i for i, end in enumerate(ends) if end > rank)
    return prefix


def main():
    rng = random.Random(90)
    for keys in ([rng.getrandbits(32) for _ in range(2048)],
                 [0, 127 << 18, 128 << 18, (1 << 32) - 1] * 512,
                 [0x80000000] * 1500 + [0x407FFFFF] * 548,
                 [0xBF800000 + (i % 256) for i in range(2048)]):
        for length in (513, 577, 1025, 2047, 2048):
            row = keys[:length] + [0] * (-length % 64)
            expected = sorted(row)
            for rank in (0, 1, len(row) - 512, len(row) - 1):
                assert coarse(row, rank) == expected[rank] >> 18
    print("Two-pass 14-bit bucket and sentinel boundary checks passed")


if __name__ == "__main__":
    main()
