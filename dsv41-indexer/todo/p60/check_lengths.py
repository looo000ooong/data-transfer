"""Check live lengths, retained outputs and strided input for long decode."""
import argparse
from pathlib import Path
import sys

import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "todo/p40"))
from validate import probe, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    mod = probe.load(args.source, args.source.stem)
    sys.modules["indexer_fwd_v41"] = mod
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as bench

    n = 32768
    q, keys, weights = bench.make_inputs(1, 1, n, 1)
    q = bench.fp4_fake_quant(q)
    keys = bench.fp4_fake_quant(keys[:, :, 0, :])
    lengths = torch.tensor([n], dtype=torch.int32)
    live = lengths.npu()
    logits = reference(q, keys, weights)

    original = mod.indexer_fwd_v41_topk(q[0], keys[0], weights[0], live)
    snapshot = tuple(t.cpu() for t in original)
    probe.check_topk(logits, lengths, original, 512)
    lengths[0] = 32703
    live.copy_(lengths)
    recent = mod.indexer_fwd_v41_topk(q[0], keys[0], weights[0], live)
    probe.check_topk(logits, lengths, recent, 512)
    for old, preserved, new in zip(original, snapshot, recent):
        assert old.data_ptr() != new.data_ptr()
        torch.testing.assert_close(old.cpu(), preserved, rtol=0, atol=0)

    padded = torch.empty((n, keys.shape[-1] * 2), dtype=keys.dtype, device=keys.device)
    strided = padded[:, ::2]
    strided.copy_(keys[0])
    assert not strided.is_contiguous()
    fallback = mod.indexer_fwd_v41_topk(q[0], strided, weights[0], live)
    probe.check_topk(logits, lengths, fallback, 512)
    probe.emit(variant=args.source.stem, live_lengths="pass",
               output_ownership="pass", strided_input="pass")


if __name__ == "__main__":
    main()
