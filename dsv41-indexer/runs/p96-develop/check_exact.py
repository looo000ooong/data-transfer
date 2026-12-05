"""Test 256-lane prefix padding and exact FP32 refinement of a 16-bit bucket."""

from collections import Counter
from itertools import accumulate
import random
import struct


def ordered_key(value):
    bits = 0 if value == 0 else struct.unpack("<I", struct.pack("<f", value))[0]
    return bits ^ (0xFFFFFFFF if bits & 0x80000000 else 0x80000000)


def cutoff_and_quota(keys):
    width = (len(keys) + 63) // 64 * 64
    keys = keys + [ordered_key(float("-inf"))] * (width - len(keys))
    prefixes = [key >> 16 for key in keys] + [0] * (-width % 256)
    rank = len(prefixes) - 512
    prefix = 0
    for shift in (8, 0):
        lo = prefix << 8
        hi = lo + 255
        bins = Counter(min(hi, max(lo, key >> shift)) - lo for key in prefixes)
        prefix = lo + next(i for i, count in enumerate(accumulate(bins[i] for i in range(256))) if count > rank)

    compact = [key for key in keys if key >> 16 == prefix]
    size = len(compact)
    pad = -size % 64
    local_rank = width - 512 - sum(key >> 16 < prefix for key in keys) + pad
    prefix >>= 2
    for shift in (12, 6, 0):
        lo = prefix << 6
        hi = lo + 63
        bins = Counter(0 if key >> shift < lo else 127 if key >> shift > hi
                       else (key >> shift) - lo + 1 for key in compact)
        bins[0] += pad
        ends = list(accumulate(bins[i] for i in range(128)))
        digit = next(i for i, count in enumerate(ends) if count > local_rank)
        prefix = lo + digit - 1
    return prefix, ends[digit] - local_rank


def main():
    rng = random.Random(96)
    near = [1 + (i % 127) * 2 ** -20 for i in range(4096)]
    for row in (near, [-x for x in near], [0.0, -0.0] * 2048,
                [rng.uniform(-10, 10) for _ in near], [0.0] * 1024 + near[:3072]):
        for visible in (513, 575, 577, 767, 769, 1025, 4095, 4096):
            keys = [ordered_key(x) for x in row[:visible]]
            kth = sorted(keys)[-512]
            assert cutoff_and_quota(keys) == (kth, 512 - sum(key > kth for key in keys))
    print("PR33-style prefix and FP32 cutoff/quota model passed")


if __name__ == "__main__":
    main()
