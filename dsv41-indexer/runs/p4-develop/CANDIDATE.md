# 候选 C2

- contract: operator-harness/candidate@2
- project_id: dsv41-indexer
- run_id: p4-develop
- candidate_id: C2
- parent: C1（runs/p2-port/source_c1.py）
- source: repos/operator/examples/indexer/indexer_fwd_v41.py（worktree codex/dsv41-indexer/operator，base 562cbc7c）
- build: `tilelang.jit(target="ascend")`；TILELANG_CACHE_DIR=runs/p4-develop/cache
- launch: `indexer_fwd_v41(q, k, weights, compress_lens)`
- environment: ubuntu162-ascend950pr r1，卡 3
- created_at: 2026-11-25T18:00:00+08:00

## 相对 C1 的改动

1. `acc` 从 `(blk_n, H)` 改为 `(H, blk_n)`；`T.gemm(q_l1, k_l1, acc, transpose_B=True)`。
2. `T.dual_copy(acc, logits_ub(H, blk_n//2))` 走 N-split；epilogue 读 `logits_ub[j, i]`，消除 shared bank 冲突。
3. `BLK_N` 128 → 512。
4. mask 仍为独立 `_mask_kernel`。

## 已知限制

- 仅 b=1。
- mask pass 对 16M 元素约 1ms，后续可考虑融合或向量化。
- 未做 n-tile pipelining / block 数调优。
