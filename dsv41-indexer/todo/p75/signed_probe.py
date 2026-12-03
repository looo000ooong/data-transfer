"""Probe top-k on a deterministic P3 row with all negative scores."""

import argparse
import importlib.util
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def main(source):
    spec = importlib.util.spec_from_file_location("p75_probe_target", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    q = torch.zeros((4, 2048, 32, 128), dtype=torch.bfloat16)
    keys = torch.zeros((4, 2048, 128), dtype=torch.bfloat16)
    weights = torch.zeros((4, 2048, 32), dtype=torch.float32)
    lengths = torch.zeros((4, 2048), dtype=torch.int32)
    q[0, 0, 0, 0] = 1
    keys[0, :, 0] = 2
    keys[0, 0, 0] = 1
    weights[0, 0, 0] = -1
    lengths[0, 0] = 1024

    indices, values = module.indexer_fwd_v41_topk_batched(
        q.npu(), keys.npu(), weights.npu(), lengths.npu(), topk=512
    )
    indices, values = indices[0, 0].cpu(), values[0, 0].cpu()
    assert ((indices >= 0) & (indices < 1024)).all().item(), indices.tolist()
    assert indices.unique().numel() == 512 and (indices == 0).any().item(), indices.tolist()
    expected = torch.where(indices == 0, -1.0, -2.0)
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
    print("P3 all-negative top-k passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    main(parser.parse_args().source)
