# 候选 C1

- contract: operator-harness/candidate@2
- project_id: dsv41-indexer
- run_id: p2-port
- candidate_id: C1
- parent: none
- source: repos/operator/examples/indexer/indexer_fwd_v41.py（worktree codex/dsv41-indexer/operator，base 562cbc7c）
- build: `tilelang.jit(target="ascend")`，运行时编译；TILELANG_CACHE_DIR=runs/p2-port/cache
- launch: `indexer_fwd_v41(q, k, weights, compress_lens)`
- environment: ubuntu162-ascend950pr r1，卡 3
- created_at: 2026-11-25T17:00:00+08:00

## 结构

- `_score_kernel`：persistent 32 blocks，1-D grid；每 tile 处理 (m_i, n_tile)；
  `T.gemm(k_l1, q_l1, acc_l0c, transpose_B=True)` → `T.dual_copy(acc, logits_ub)` →
  `T.SimtVF` 内按 head 加权求和 → `T.dual_copy(out_ub, o_flat)`。
- `_mask_kernel`：persistent 32 blocks，按 `compress_lens` 写 `-inf`。
- host：`indexer_fwd_v41` 负责 shape 校验、launch、mask。

## 已知限制

- prefill 比 torch 慢约 2x（q 每 n-tile 重载、无 pipelining、32 blocks）。
- mask 是独立 pass（dual_copy 的 AIV 对半切分不暴露行偏移）。
- 仅 b=1。
