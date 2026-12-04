"""Check exact rank at coarse-bucket boundaries and on very large buckets."""

import argparse
from pathlib import Path
import random
import struct
import sys


def ordered_key(value):
    bits = 0 if value == 0 else struct.unpack("<I", struct.pack("<f", value))[0]
    return bits ^ (0xFFFFFFFF if bits & 0x80000000 else 0x80000000)


def check_model():
    rng = random.Random(87)
    near = [1 + (i % 128) * 2 ** -20 for i in range(2048)]
    for row in (near, [-x for x in near], [0.0, -0.0] * 1024,
                [rng.uniform(-9, 9) for _ in near], [0.0] * 1024 + near[:1024]):
        for length in (513, 575, 576, 577, 1023, 1024, 1025, 2047, 2048):
            keys = [ordered_key(x) for x in row[:length]]
            keys += [ordered_key(float("-inf"))] * (-length % 64)
            rank = len(keys) - 512
            prefix = sorted(k >> 18 for k in keys)[rank]
            keep = [k for k in keys if k >> 18 == prefix]
            lower_count = sum(k >> 18 < prefix for k in keys)
            slots = [-1] * (-len(keep) % 64) + keep
            assert sorted(slots)[rank - lower_count + len(slots) - len(keep)] == sorted(keys)[rank]
    print("CPU reference rank passed for small, large, tied and padded coarse buckets")


def check_device(path):
    import torch

    project = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project / "todo/p37"))
    import probe

    mod = probe.load(path, path.stem)
    q = torch.zeros((4, 2048, 32, 128), dtype=torch.bfloat16)
    keys = torch.zeros((4, 2048, 128), dtype=torch.bfloat16)
    weights = torch.zeros((4, 2048, 32), dtype=torch.float32)
    lengths = torch.zeros((4, 2048), dtype=torch.int32)
    keys[:, :, 0] = 1
    keys[:, :, 1] = (torch.arange(2048) % 128).to(torch.bfloat16)
    keys[:, 1536:, 0] = 2
    q[:, :4, 0, 0] = q[:, :4, 1, 1] = 1
    weights[:, 0, 0], weights[:, 0, 1] = 1, 2 ** -20
    weights[:, 1, 0], weights[:, 1, 1] = -1, -(2 ** -20)
    weights[:, 3, 0], weights[:, 3, 1] = 1, 2 ** -20
    lengths[:, :4] = torch.tensor([1025, 1537, 2047, 2048])

    ix, val = mod.indexer_fwd_v41_topk_batched(q.npu(), keys.npu(), weights.npu(), lengths.npu(), topk=512)
    ix, val = ix[:, :4].cpu(), val[:, :4].cpu()
    for batch in range(4):
        for row, visible in enumerate(lengths[batch, :4].tolist()):
            w = weights[batch, row]
            scores = keys[batch, :visible, 0].float() * w[0] + keys[batch, :visible, 1].float() * w[1]
            expected = scores.argsort(descending=True, stable=True)[:512].sort().values
            torch.testing.assert_close(ix[batch, row], expected.to(torch.int32), atol=0, rtol=0)
            torch.testing.assert_close(val[batch, row], scores[expected], atol=0, rtol=0)
    print("P3 exact FP32 threshold, stable ties, mixed prefixes and large buckets passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    opts = parser.parse_args()
    check_model()
    if opts.source:
        check_device(opts.source)
