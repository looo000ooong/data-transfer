"""PR33 decode diagnostic on Ascend 950PR, with an unchanged BF16 ranking contract."""

import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time


CASES = {"P4": (1, 2048, 256, 2), "P5": (16, 2048, 512, 3), "P7": (1, 32768, 512, 3)}
CORES = 28
TOP = 512


def build(package, out, case):
    sys.path.insert(0, str(package.parent))
    fp8 = importlib.import_module(f"{package.name}.decode")
    code = Path(fp8.__file__).read_text(encoding="utf-8")
    if code.count('"float8_e4m3fn"') != 6 or code.count("use_par2 = batch < 8") != 1:
        raise ValueError("Unexpected pinned PR33 decode source")
    controls = {}
    for dtype in ("float8_e4m3fn", "bfloat16"):
        src = out / f"decode_{dtype}_one_l0b.py"
        control = code.replace('"float8_e4m3fn"', f'"{dtype}"')
        control = control.replace("key_l0_ver = 1 if tile >= 512 else 2", "key_l0_ver = 1")
        control = control.replace("use_par2 = batch < 8", "use_par2 = par_shards > 1 and batch < 8")
        src.write_text(control, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(f"{package.name}.{src.stem}", src)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        controls[dtype] = module
    batch, keys, tile, stages = CASES[case]
    configs = {
        "fp8_native": (fp8, tile, stages, 8),
        "fp8_tile256": (controls["float8_e4m3fn"], 256, stages, 8),
        "bf16_tile256": (controls["bfloat16"], 256, stages, 8),
    }
    if case == "P7":
        configs["bf16_unsharded"] = (controls["bfloat16"], 256, stages, 1)
    return {name: (mod.decode_fused_kernel(batch, keys, TOP, launch_blocks=CORES,
                                           tile=width, pipe_stages=depth, par_shards=shards), shards)
            for name, (mod, width, depth, shards) in configs.items()}


def validate(torch, indices, q, keys, weights):
    ids = indices.cpu().long()
    scores = ((q.float() @ keys.float().transpose(1, 2)).relu() * weights[:, :, None]).sum(1)
    scores = scores.to(torch.bfloat16)
    assert ((ids >= 0) & (ids < keys.shape[1])).all().item(), ids
    assert (ids.sort(1).values[:, 1:] > ids.sort(1).values[:, :-1]).all().item(), ids
    got = scores.gather(1, ids).sort(1, descending=True).values
    torch.testing.assert_close(got, scores.topk(TOP, dim=1).values, atol=0, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lower", action="store_true")
    parser.add_argument("--profile", choices=("fp8_native", "bf16_tile256", "fp8_tile256", "bf16_unsharded"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import tilelang

    variants = build(args.package.resolve(), args.out, args.case)
    if args.lower:
        for name, (kernel, _) in variants.items():
            artifact = tilelang.lower(kernel, target="ascend")
            (args.out / f"{name}.asc").write_text(artifact.kernel_source, encoding="utf-8")
        return

    import torch
    import torch_npu  # noqa: F401

    batch, key_count, _, _ = CASES[args.case]
    gen = torch.Generator().manual_seed(81)
    q = torch.randint(-4, 5, (batch, 32, 128), generator=gen, dtype=torch.int8)
    keys = torch.randint(-4, 5, (batch, key_count, 128), generator=gen, dtype=torch.int8)
    weights = torch.randint(1, 9, (batch, 32), generator=gen).float() / 32
    qs = torch.ones((batch, 32), dtype=torch.float32).npu()
    ks = torch.ones(batch * key_count, dtype=torch.float32).npu()
    w = weights.npu()
    calls = {}
    names = (args.profile,) if args.profile else variants
    for name in names:
        kernel, shards = variants[name]
        launch = tilelang.compile(kernel, target="ascend")
        if name.startswith("fp8"):
            dtype = torch.float8_e4m3fn
            qn, kn = (t.to(dtype).view(torch.uint8).npu().view(dtype).reshape(-1, 128) for t in (q, keys))
        else:
            qn, kn = (t.to(torch.bfloat16).npu().reshape(-1, 128) for t in (q, keys))
        packed = torch.empty((batch, key_count), device="npu", dtype=torch.uint16)
        candidate_keys = torch.empty((batch, shards, TOP), device="npu", dtype=torch.uint16)
        candidate_ids = torch.empty_like(candidate_keys)
        output = torch.empty((batch, TOP), device="npu", dtype=torch.int32)
        inputs = (qn, kn, qs, ks, w, packed, packed, candidate_keys, candidate_keys.flatten(1),
                  candidate_ids, candidate_ids.flatten(1), output)
        call = lambda fn=launch, values=inputs: fn(*values)
        for _ in range(1 if args.profile else 3):
            call()
            torch.npu.synchronize()
        if not args.profile:
            validate(torch, output, q, keys, weights)
            print(json.dumps({"case": args.case, "variant": name, "precision": "pass"}), flush=True)
        calls[name] = call
    if args.profile:
        return

    samples = {name: [] for name in calls}
    for trial in range(6):
        for name in (list(calls) if trial % 2 == 0 else reversed(calls)):
            start = time.perf_counter()
            for _ in range(10):
                calls[name]()
            torch.npu.synchronize()
            samples[name].append((time.perf_counter() - start) * 100_000)
    for name, values in samples.items():
        print(json.dumps({"case": args.case, "variant": name, "p50_us": statistics.median(values),
                          "p90_us": max(values), "samples_us": values, "calls_per_sample": 10}), flush=True)


if __name__ == "__main__":
    main()
