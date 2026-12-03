"""Compare the prefill selector against exact Torch ranks on signed scores."""

import argparse
import importlib.util
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def check(source, shape):
    spec = importlib.util.spec_from_file_location("p76_target", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    batch, rows = (1, 4096) if shape == "P2" else (4, 2048)
    q = torch.zeros((batch, rows, 32, 128), dtype=torch.bfloat16)
    keys = torch.zeros((batch, 2048, 128), dtype=torch.bfloat16)
    weights = torch.zeros((batch, rows, 32), dtype=torch.float32)
    lengths = torch.zeros((batch, rows), dtype=torch.int32)
    lane = torch.arange(2048)
    keys[0, :, 0] = 2
    keys[0, 0, 0] = 1
    keys[0, :, 1] = (lane % 19 - 9).to(torch.bfloat16)
    keys[0, :, 2] = 1
    keys[0, :, 3] = (lane % 13).to(torch.bfloat16)

    q[0, 0, 0, 0], weights[0, 0, 0] = 1, -1
    q[0, 1, 0, 1], weights[0, 1, 0] = 1, 1
    q[0, 1, 1, 1], weights[0, 1, 1] = -1, -1
    q[0, 3, 0, 2], weights[0, 3, 0] = 1, 1
    q[0, 3, 1, 3], weights[0, 3, 1] = 1, 2**-20
    lengths[0, :5] = torch.tensor([1024, 1025, 513, 2048, 511])

    inputs = tuple(t.npu() for t in (q, keys, weights, lengths))
    if batch == 1:
        indices, values = module.indexer_fwd_v41_topk(*(t[0] for t in inputs), topk=512)
        indices, values = indices.unsqueeze(0), values.unsqueeze(0)
    else:
        indices, values = module.indexer_fwd_v41_topk_batched(*inputs, topk=512)
    indices, values = indices[0, :6].cpu(), values[0, :6].cpu()

    scores = ((q[0, :6].float() @ keys[0].float().T).relu() * weights[0, :6, :, None]).sum(1)
    for row, visible in enumerate(lengths[0, :6].tolist()):
        count = min(512, visible)
        picked = indices[row, :count]
        assert ((picked >= 0) & (picked < visible)).all().item(), (shape, row, picked.tolist())
        assert (picked[1:] > picked[:-1]).all().item(), (shape, row, picked.tolist())
        torch.testing.assert_close(values[row, :count], scores[row, picked.long()], rtol=0, atol=0)
        torch.testing.assert_close(values[row, :count].sort(descending=True).values,
                                   scores[row, :visible].topk(count).values, rtol=0, atol=0)
        assert (indices[row, count:] == -1).all().item(), (shape, row, "padding indices")
        assert torch.isneginf(values[row, count:]).all().item(), (shape, row, "padding values")
    print(f"{shape} signed, zero, near-tie and boundary rows passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("shape", choices=("P2", "P3"))
    args = parser.parse_args()
    check(args.source, args.shape)
