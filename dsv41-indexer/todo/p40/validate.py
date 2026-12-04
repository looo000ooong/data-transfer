import sys
from pathlib import Path
from types import SimpleNamespace

from run import PROJECT

sys.path.insert(0, str(PROJECT / "todo/p37"))
import probe
import torch


def reference(q, k, weights):
    batch, rows, heads, dim = q.shape
    q, k, weights = (x.cpu().float() for x in (q, k, weights))
    logits = torch.empty(batch, rows, k.shape[1], dtype=torch.float32)
    for b in range(batch):
        for r in range(0, rows, 16):
            q_tile = q[b, r:r+16]
            dot = q_tile.reshape(-1, dim) @ k[b].T
            dot = dot.reshape(-1, heads, k.shape[1])
            logits[b, r:r+16] = (dot.relu_() * weights[b, r:r+16, :, None]).sum(dim=1)
    return logits.flatten(0, 1)


def main(src, case, *names, paired_cann=False):
    names = names or (["B_fix", "C_offset"] if case in ("P2", "P3") else ["B_fix"])
    mods = {name: probe.load(src / f"{name}.py", name) for name in names}
    sys.modules["indexer_fwd_v41"] = mods[names[0]]
    sys.path.insert(0, str(PROJECT / "bench"))
    import bench_spec as spec

    _, b, s, length, ratio, _ = next(row for row in spec.CASES if row[0] == case)
    n = length // ratio
    k_count = min(512, n)
    q, keys, weights = spec.make_inputs(b, s, n, ratio)
    q = spec.fp4_fake_quant(q)
    keys = spec.fp4_fake_quant(keys[:, :, 0, :])
    lengths = spec.visible_lens(s, n, ratio).repeat(b, 1)
    lens = lengths.npu()
    expected = reference(q, keys, weights)
    calls = {}
    pad = (-n) % 512
    single_keys = torch.cat((keys[0], keys.new_zeros(pad, spec.D))) if b == 1 and pad else keys[0]
    for name, mod in mods.items():
        if name == "q_flat" and case in ("P1", "P2", "P3"):
            dense = mod.indexer_fwd_v41_batched(q, keys, weights, lens, apply_mask=False)
            dense = dense[..., :n].flatten(0, 1).cpu()
            torch.testing.assert_close(dense, expected, atol=1e-4, rtol=1e-4)
            probe.emit(case=case, variant=name, dense_correctness="pass",
                       dense_max_abs=(dense - expected).abs().max().item())
        if b == 1:
            logical_p1 = ("p1_identity", "p1_live_lengths", "p48_control",
                          "p49_live_lengths", "p49_mask_guard",
                          "p50_packed_guard", "p50_hist_register",
                          "p51_refine_fused", "p51_refine_operands", "p52_compact_tail",
                          "p54_epilogue_unroll4", "p54_epilogue_two_chains",
                          "p55_decode_lane_max", "p56_p4_n128", "p58_decode_fast",
                          "p59_prepared", "p60_long_decode_fast", "p61_group_max",
                          "p62_compact_lengths", "p63_no_hi_store", "p63_refine_mul_scale",
                          "p64_pair_wave_reverse", "p66_gemm_pair_early",
                          "p66_fixpipe_pair_early", "p67_k_offset", "p67_lengths_prefetch",
                          "p68_producer_first", "p69_n256", "p69_n256_l0",
                          "p70_p3_n128", "p70_p3_stage3", "p70_p2_n256",
                          "p70_p2_n256_stage3", "p73_visible_loop", "p73_visible_offset", "p75_vmula",
                          "p76_exact_radix", "p77_signed_fallback", "p80_live_qresident")
            key_input = keys[0] if case == "P1" and name in logical_p1 else single_keys
            fn = lambda mod=mod, key=key_input: mod.indexer_fwd_v41_topk(q[0], key, weights[0], lens[0], topk=k_count)
        else:
            fn = lambda mod=mod: mod.indexer_fwd_v41_topk_batched(q, keys, weights, lens, topk=k_count)
        if case in ("P2", "P3") and name in ("C_offset", "m_split_gm", "hybrid"):
            packed = lens.reshape(-1, 1).expand(-1, 64).contiguous()
            scratch = torch.empty((b*s, n), device=q.device, dtype=torch.float32)
            idx = torch.empty((b*s, k_count), device=q.device, dtype=torch.int32)
            val = torch.empty_like(idx, dtype=torch.float32)
            kernel = mod._fused_kernel(b*s, n, k_count, cap=2048, rows_per_batch=s)
            for _ in range(3):
                scratch.fill_(float("nan"))
                kernel(q.reshape(-1, spec.D), keys.reshape(-1, spec.D),
                       weights.reshape(-1, spec.H), lens.reshape(-1), packed, scratch, idx, val)
                probe.check_topk(expected, lengths.reshape(-1), (idx, val), k_count)
        idx, val = fn()
        probe.check_topk(expected, lengths.reshape(-1),
                         (idx.reshape(-1, k_count), val.reshape(-1, k_count)), k_count)
        probe.emit(case=case, variant=name, correctness="pass")
        calls[name] = fn
    if paired_cann:
        calls["CANN"] = spec.baseline_call(q, keys.unsqueeze(2), weights, b, s, n, k_count, ratio, s > 1)
    probe.measure(case, calls, SimpleNamespace(warmup=3, samples=6, inner=10))
    if paired_cann:
        return
    _, _, cann = spec.run_baseline(q, keys.unsqueeze(2), weights, b, s, n, k_count, ratio, s > 1)
    probe.emit(case=case, cann_amort_us=cann)


if __name__ == "__main__":
    args = sys.argv[3:]
    main(Path(sys.argv[1]), sys.argv[2], *(arg for arg in args if arg != "--paired-cann"),
         paired_cann="--paired-cann" in args)
