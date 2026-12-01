"""Per-shape breakdown for P1-P8: score(mask) / score(nomask) / topk / full / baseline."""
import sys, time, torch, torch_npu

sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p1-baseline")
sys.path.insert(0, "/tmp/p12")
import indexer_fwd_v41 as M
import bench_spec as B

H, D = 32, 128


def tm(fn, warm=5, rep=20):
    for _ in range(warm):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(rep):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / rep * 1e6


def main():
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    print("case B S C K | base full scoreM scoreN mask topk full_ours", flush=True)
    for cid, b, s, L, r, role in B.CASES:
        if only and cid not in only:
            continue
        C = L // r
        K = min(512, C)
        if C == 0:
            continue
        prefill = s > 1
        q, k, w = B.make_inputs(b, s, C, r)
        tb = None
        try:
            _, _, tb = B.run_baseline(q, k, w, b, s, C, K, r, prefill)
        except Exception as e:
            print(f"{cid} baseline ERR {str(e)[:100]}", flush=True)
        qq = B.fp4_fake_quant(q)
        kk = B.fp4_fake_quant(k[:, :, 0, :])
        if s == 1:
            lens = torch.full((b, s), C, dtype=torch.int32)
        else:
            lens = torch.tensor([[(i + 1) // r for i in range(s)] for _ in range(b)], dtype=torch.int32)
        ln = lens.npu()
        if b == 1:
            q1, k1, w1, l1 = qq[0], kk[0], w[0], ln[0]
            n_pad = ((C + 511) // 512) * 512
            if n_pad > C:
                k1 = torch.cat([k1, k1.new_zeros(n_pad - C, D)], dim=0)
            f_scoreM = lambda: M.indexer_fwd_v41(q1, k1, w1, l1, apply_mask=True)
            f_scoreN = lambda: M.indexer_fwd_v41(q1, k1, w1, l1, apply_mask=False)
            f_full = lambda: M.indexer_fwd_v41_topk(q1, k1, w1, l1, topk=K)
        else:
            f_scoreM = lambda: M.indexer_fwd_v41_batched(qq, kk, w, ln, apply_mask=True)
            f_scoreN = lambda: M.indexer_fwd_v41_batched(qq, kk, w, ln, apply_mask=False)
            f_full = lambda: M.indexer_fwd_v41_topk_batched(qq, kk, w, ln, topk=K)
        try:
            lg = f_scoreM()
            n = lg.shape[-1]
            lg2 = lg.reshape(-1, n)
            f_topk = lambda: M.topk_tl(lg2, K, ln.reshape(-1))
            tM = tm(f_scoreM)
            tN = tm(f_scoreN)
            tT = tm(f_topk)
            tF = tm(f_full)
            print(f"{cid} {b} {s} {C} {K} | {tb if tb else -1:.1f} {tF:.1f} {tM:.1f} {tN:.1f} {tM-tN:.1f} {tT:.1f} {tF:.1f}", flush=True)
        except Exception as e:
            print(f"{cid} ours ERR {str(e)[:140]}", flush=True)


if __name__ == "__main__":
    main()
