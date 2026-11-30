# 候选 C8：C7 + score group 循环 T.Pipelined(num_stages=4)

<!-- harness-metadata -->
- contract: operator-harness/candidate@4
- candidate_id: C8
- parent: C7 (runs/p12-develop)
- run_id: p14-develop
- created_at: 2026-11-28T10:00:00+08:00
<!-- /harness-metadata -->

## 变更

- `indexer_fwd_v41.py` 的 big/small score kernel：group 循环
  `T.serial` → `T.Pipelined(..., num_stages=4)`，让 AIC gemm 与 AIV epilogue 跨 group 重叠。
- topk 保持 C7（微优化无收益，已回退）。

## 源码身份

- repos/operator/examples/indexer/indexer_fwd_v41.py sha256
  a98e9d564a52bb8a3b4ac111e58d2a5c7bc1c4d3037c8818f41d24e6e4ed822e

## 验证

- score 输出与 C7 逐元素 maxdiff=0（5 shape）。
- score 单测：pre-1024-16k 540.5→510.3，pre-512-16k 285.1→273.2。
