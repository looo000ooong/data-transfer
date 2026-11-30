import sys, time, torch, torch_npu, tilelang
import tilelang.ascend.language as T

sys.path.insert(0, "/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer")
import indexer_fwd_v41 as C10

H, D, BLK_N, NB, QG, VL = 32, 128, 512, 28, 2, 64


@tilelang.jit(target="ascend")
def _score_split(h: int = H, d: int = D, blk_n: int = BLK_N, num_blocks: int = NB,
                 mchunks: int = 1, gpc: int = 1, qg: int = QG, m: int = 0, n: int = 0,
                 stages: int = 2):
    half = blk_n // 2
    ghalf = blk_n // 4          # 128 per AIV per gemm
    nchunk = half // VL

    @T.prim_func
    def main(
        q: T.Tensor((m * h, d), "bfloat16"),
        k: T.Tensor((n, d), "bfloat16"),
        w: T.Tensor((m, h), "float32"),
        o: T.Tensor((m * n,), "float32"),
    ):
        nt = n // blk_n
        with T.Kernel(num_blocks) as bx:
            for t in T.Persistent([nt * mchunks], num_blocks, bx):
                kt = t // mchunks
                mc = t % mchunks
                k_l1a = T.alloc_l1((blk_n // 2, d), "bfloat16")
                k_l1b = T.alloc_l1((blk_n // 2, d), "bfloat16")
                q_l1a = T.alloc_l1((qg * h, d), "bfloat16")
                q_l1b = T.alloc_l1((qg * h, d), "bfloat16")
                acc0 = T.alloc_l0c((qg * h, blk_n // 2), "float32")
                acc1 = T.alloc_l0c((qg * h, blk_n // 2), "float32")
                lg0 = T.alloc_shared((qg * h, half), "float32")
                lg1 = T.alloc_shared((qg * h, half), "float32")
                w_a = T.alloc_shared((qg, h), "float32")
                w_b = T.alloc_shared((qg, h), "float32")
                ob0 = T.alloc_shared((qg * half,), "float32")
                ob1 = T.alloc_shared((qg * half,), "float32")

                T.copy(k[kt * blk_n, 0], k_l1a)
                T.copy(k[kt * blk_n + blk_n // 2, 0], k_l1b)
                for gp in T.Pipelined(gpc // 2, num_stages=stages):
                    for acc, lg, ob, off, qb, wb in ((acc0, lg0, ob0, 0, q_l1a, w_a), (acc1, lg1, ob1, 1, q_l1b, w_b)):
                        g = mc * gpc + gp * 2 + off
                        im0 = g * qg
                        T.copy(q[im0 * h, 0], qb)
                        T.copy(w[im0, 0], wb)
                        T.gemm(qb, k_l1a, acc, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc, lg[:, 0:ghalf])
                        T.gemm(qb, k_l1b, acc, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc, lg[:, ghalf:half])
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for qi in T.unroll(qg):
                                accv = T.simd.alloc_local((nchunk,), "float32")
                                for c in T.unroll(nchunk):
                                    accv[c] = T.simd.vdup(0.0, "float32", full)
                                for j in T.serial(h):
                                    for c in T.unroll(nchunk):
                                        xr = T.simd.vld(lg[qi * h + j, c * VL])
                                        accv[c] = T.simd.vadd(
                                            accv[c],
                                            T.simd.vmuls(T.simd.vrelu(xr, full), wb[qi, j], full),
                                            full,
                                        )
                                for c in T.unroll(nchunk):
                                    T.simd.vsts(ob[qi * half + c * VL], accv[c], full)
                        for qi in T.unroll(qg):
                            base = (im0 + qi) * n + kt * blk_n
                            T.dual_copy(ob[qi * half : qi * half + ghalf], o[base : base + blk_n // 2])
                            T.dual_copy(ob[qi * half + ghalf : (qi + 1) * half], o[base + blk_n // 2 : base + blk_n])

    return main


def bench(fn, warm=5, rep=20):
    for _ in range(warm):
        fn()
    torch.npu.synchronize(); ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); torch.npu.synchronize(); ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort(); return ts[len(ts) // 2]


def params(m, n):
    ngroups = m // QG
    want = max(1, (896 if m >= 512 else 224) // (n // BLK_N))
    cap = max(1, ngroups // 2)
    mchunks = 1
    while mchunks * 2 <= min(cap, want):
        mchunks *= 2
    return mchunks, ngroups // mchunks


m, n = 1024, 16384
mchunks, gpc = params(m, n)
print(f"m={m} n={n} mchunks={mchunks} gpc={gpc}")
torch.manual_seed(0)
q = torch.randn(m * H, D, dtype=torch.bfloat16).npu()
k = torch.randn(n, D, dtype=torch.bfloat16).npu()
w = torch.rand(m, H, dtype=torch.float32).npu()
o = torch.empty((m * n,), dtype=torch.float32).npu()

base = C10._score_kernel_big(H, D, BLK_N, NB, mchunks, gpc, QG, m, n)
base(q, k, w, o); torch.npu.synchronize()
tb = bench(lambda: base(q, k, w, o))
print(f"c10 score base  {tb:.1f} us")

ref = o.clone()
for st in [2, 3, 4]:
    try:
        fn = _score_split(H, D, BLK_N, NB, mchunks, gpc, QG, m, n, st)
        o.zero_()
        fn(q, k, w, o); torch.npu.synchronize()
        err = (o - ref).abs().max().item()
        t = bench(lambda: fn(q, k, w, o))
        print(f"c10 score split st{st}  {t:.1f} us  err {err:.2e}", flush=True)
    except Exception as e:
        print(f"c10 score split st{st}  ERR {str(e)[:120]}", flush=True)
