"""Compare the pinned PR33 topology on P3 with native FP8 and BF16 inputs."""

import argparse
import importlib
import json
from pathlib import Path
import statistics
import sys
import time


B, S, C, R, TOP = 4, 2048, 2048, 1, 512


def builders(package_path, output):
    sys.path.insert(0, str(package_path.parent))
    module = importlib.import_module(f"{package_path.name}.prefill")
    source = Path(module.__file__).read_text(encoding="utf-8")
    if source.count('"float8_e4m3fn"') != 6:
        raise ValueError("Unexpected PR33 prefill dtype sites")
    bf16_path = output / "prefill_bf16.py"
    bf16_path.write_text(source.replace('"float8_e4m3fn"', '"bfloat16"'), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"{package_path.name}.prefill_bf16", bf16_path)
    bf16 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bf16
    spec.loader.exec_module(bf16)
    return {"fp8": module.prefill_kernel, "bf16": bf16.prefill_kernel}


def check(torch, output, q, k, weights):
    for batch in (0, B - 1):
        for row in (0, 511, 512, 1024, S - 1):
            visible = row + 1
            count = min(visible, TOP)
            picked = output[batch, row, 0, :count].long().cpu()
            assert ((picked >= 0) & (picked < visible)).all().item(), (batch, row, picked)
            assert picked.unique().numel() == count, (batch, row, picked)
            assert (output[batch, row, 0, count:].cpu() == -1).all().item(), (batch, row)
            logits = (q[batch, row].float() @ k[batch, :visible, 0].float().T).relu()
            scores = (logits * weights[batch, row, :, None]).sum(0).to(torch.bfloat16)
            torch.testing.assert_close(scores[picked].sort(descending=True).values,
                                       scores.topk(count).values, atol=0, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("lower", "paired", "fp8", "bf16"), default="paired")
    parser.add_argument("--cores", type=int, default=28)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    import tilelang

    kernels = builders(args.package.resolve(), args.output)
    if args.mode == "lower":
        for name, builder in kernels.items():
            try:
                artifact = tilelang.lower(builder(B, S, C, R, TOP, args.cores), target="ascend")
            except Exception as error:
                if name == "fp8":
                    raise
                print(f"BF16 topology lowering failed: {error}", flush=True)
            else:
                (args.output / f"{name}-P3.asc").write_text(artifact.kernel_source, encoding="utf-8")
        return

    import torch
    import torch_npu  # noqa: F401

    generator = torch.Generator().manual_seed(78)
    q = torch.randint(-4, 5, (B, S, 32, 128), generator=generator, dtype=torch.int8)
    k = torch.randint(-4, 5, (B, C, 1, 128), generator=generator, dtype=torch.int8)
    weights = torch.randint(1, 9, (B, S, 32), generator=generator).float() / 32
    qs = torch.ones((B * S, 32), dtype=torch.float32).npu()
    ks = torch.ones(B * C, dtype=torch.float32).npu()
    w = weights.reshape(-1, 32).npu()
    modes = tuple(kernels) if args.mode == "paired" else (args.mode,)
    calls = {}
    for name in modes:
        dtype = torch.float8_e4m3fn if name == "fp8" else torch.bfloat16
        try:
            kernel = tilelang.compile(kernels[name](B, S, C, R, TOP, args.cores), target="ascend")
            if name == "fp8":
                qn, kn = (x.to(dtype).view(torch.uint8).npu().view(dtype).reshape(-1, 128) for x in (q, k))
            else:
                qn, kn = (x.to(dtype).npu().reshape(-1, 128) for x in (q, k))
            result = torch.empty((B, S // 8, 2, 4, TOP), dtype=torch.int32, device="npu")
            call = lambda fn=kernel, inputs=(qn, kn, qs, ks, w, result): fn(*inputs)
            for _ in range(3 if args.mode == "paired" else 1):
                call()
                torch.npu.synchronize()
            if args.mode == "paired":
                check(torch, result.view(B, S, 1, TOP), q, k, weights)
                print(json.dumps({"variant": name, "sampled_precision": "pass"}), flush=True)
            calls[name] = call
        except Exception as error:
            if name == "fp8" or args.mode != "paired":
                raise
            print(json.dumps({"variant": name, "error": repr(error)}), flush=True)

    if args.mode != "paired":
        return
    samples = {name: [] for name in calls}
    calls_per_sample = 10
    for trial in range(6):
        order = list(calls) if trial % 2 == 0 else list(reversed(calls))
        for name in order:
            start = time.perf_counter()
            for _ in range(calls_per_sample):
                calls[name]()
            torch.npu.synchronize()
            elapsed_us = (time.perf_counter() - start) * 1_000_000
            samples[name].append(elapsed_us / calls_per_sample)
    for name, times in samples.items():
        print(json.dumps({"variant": name, "p50_us": statistics.median(times),
                          "p90_us": max(times), "samples_us": times,
                          "calls_per_sample": calls_per_sample}), flush=True)


if __name__ == "__main__":
    main()
