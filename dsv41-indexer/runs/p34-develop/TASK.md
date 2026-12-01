# 任务：p34-develop — topk 平凡快路径

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- project_id: dsv41-indexer
- run_id: p34-develop
- node: develop
- operation: implement-and-validate
- parent_candidate: runs/p33-develop/attempts/a3-scanbound/CANDIDATE.py
- record_revision: 1
<!-- /harness-metadata -->

## 假设

当某行可见长度 `cl <= K` 时，top-k 就是全部可见位置，可直接输出
`0..cl-1` + 尾部 `-1/-inf`，跳过 max/直方图/细化/压缩。

探针（topk 单算子，µs）：current / trivial / copy-only
P1 ~29 / 14 / 16.5；P2 142.8 / 34.6 / 42.0；P3 271.3 / 56.2 / 67.3。

## 范围

- 只改 `_topk_kernel`，不改 score/mask。
- 分支只对 `n <= 1024` 编译（避免大 shape 代码膨胀拖慢完整路径）。
- 验收：test_complete + test_batched 全过；确定性 3 连跑一致；P1–P8 不慢于父候选。
