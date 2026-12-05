"""Cross-check edge-bin clamping and the final inclusive rank."""

from collections import Counter
from itertools import accumulate
import random


def cutoff_and_quota(keys, rank):
    prefix = 0
    for shift in (24, 16, 8, 0):
        lo = prefix << 8
        hi = lo + 255
        hist = Counter(min(hi, max(lo, key >> shift)) - lo for key in keys)
        ends = list(accumulate(hist[i] for i in range(256)))
        digit = sum(cum <= rank for cum in ends)
        prefix = lo + digit
    return prefix, ends[digit] - rank


def main():
    rng = random.Random(92)
    for row in ([0, 255, 256, 0x80000000, 0xFFFFFFFF] * 819 + [255],
                [0x80000000] * 4096,
                [0xBF800000 + (i % 256) for i in range(4096)],
                [rng.getrandbits(32) for _ in range(4096)]):
        for visible in (513, 575, 1025, 2047, 4095, 4096):
            keys = row[:visible] + [0] * (-visible % 64)
            rank = len(keys) - 512
            cutoff = sorted(keys)[rank]
            quota = 512 - sum(key > cutoff for key in keys)
            assert cutoff_and_quota(keys, rank) == (cutoff, quota)
    print("8-bit radix cutoff and exact quota passed")


if __name__ == "__main__":
    main()
