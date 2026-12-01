# 任务：p36-develop — score 跳过不可见 causal tile + topk 扫描收窄

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- project_id: dsv41-indexer
- run_id: p36-develop
- node: develop
- operation: implement-and-validate
- parent_candidate: runs/p35-develop/attempts/a1-trivial/CANDIDATE.py
- record_revision: 1
<!-- /harness-metadata -->

## 假设

1. P2/P3 的 prefill 中，对固定 K tile，只有行号足够大的 query 才可见。整块
   `(b, kt, mc)` 都不可见时，可跳过 K load、GEMM、Fixpipe 与归约。causal 规则下
   预计跳过 37.5% 的 GEMM。
2. topk 的 max/直方图/compaction 只需扫描 `ceil(cl/64)` 个向量，不必扫满整行；
   只 mask 含 `cl` 边界的向量即可。
3. `indexer_fwd_v41_topk_batched(..., apply_mask=False)` 把补齐列当全可见，负分数时
   可能返回 `idx >= C`。

## 范围

- score：`_score_kernel_big` 增加编译期 `use_vis` + `vis`，只对 `n>BLK_N_BIG` 启用。
- topk：新增编译期 `scan` 开关，只对 `S>1 且 n>=2048` 编译（避免拖慢 P1/decode）。
- 修复 topk `cl<k` 的 `cp-k` uint16 回绕（本轮新发现的既有 bug）。
- 修复 batched 补齐列 bug（总是传逻辑长度）。
- 验收：P2/P3 可见区误差 0；cl 矩阵 0/1/63/64/65/511/512/513 全对；P1–P8 不慢于 p35。
