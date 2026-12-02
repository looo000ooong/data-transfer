# 节点结果：mixed 端到端 −7%/−6%；signed_tilelang 解决 ≤2048 负分数

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p38-develop
- node: develop
- operation: implement-and-validate
- task: todo/p38/README.md
- record_revision: 1
- status: completed
- accuracy_status: partial（negative_scores 在 p37/mixed 仍未过；signed_tilelang 已过）
- performance_status: measured
- regression_cause: none
- candidate_manifest: sources/mixed.py
<!-- /harness-metadata -->

## 1. 控制组

Git `487001e` 的 p37 交付。组件 P2/P3：score 222.3/340.4 µs、topk 123.9/244.9 µs。
端到端 P2/P3：约 383/664 µs（本 e2e 口径，含 fake-quant 输入）。

## 2. 组件探针（候选/基线）

| 候选 | score P2 | score P3 | topk P2 | topk P3 |
|---|---|---|---|---|
| score_fma | 0.955 | 0.999 | — | — |
| score_unroll | 1.470 | 1.446 | — | — |
| topk_cap | — | — | 1.050 | 1.050 |
| topk_max | — | — | 1.002 | 1.001 |
| topk_fill | — | — | 1.002 | 1.005 |
| topk_indices | — | — | 0.971 | 0.968 |
| topk_copy | — | — | 0.914 | 0.911 |
| topk_combined | — | — | 1.014 | 1.013 |
| mixed | 0.953 | 1.000 | 0.902 | 0.901 |

## 3. 端到端（候选/p37）

| 候选 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 |
|---|---|---|---|---|---|---|---|---|
| score_fma | 0.989 | 0.980 | 1.000 | 0.991 | 1.001 | 0.986 | 1.007 | 0.993 |
| score_unroll | 1.146 | 1.278 | 1.233 | 0.994 | 0.993 | 0.996 | 1.003 | 1.007 |
| topk_cap | 0.991 | 1.011 | 1.016 | 1.006 | 1.001 | 1.001 | 1.002 | 1.001 |
| topk_max | 0.996 | 1.001 | 0.999 | 0.972 | 1.010 | 1.007 | 1.002 | 1.001 |
| topk_fill | 1.003 | 0.999 | 1.003 | 0.995 | 1.002 | 1.005 | 0.995 | 1.002 |
| topk_indices* | 0.988 | 0.971 | 0.966 | 1.024 | 1.005 | 1.004 | 1.006 | 1.001 |
| topk_copy | 1.003 | 0.972 | 0.966 | 1.004 | 0.976 | 1.018 | 1.001 | 0.991 |
| topk_combined | 1.000 | 1.003 | 1.003 | 0.997 | 0.977 | 0.977 | 0.998 | 1.002 |
| mixed | 0.987 | 0.928 | 0.941 | 1.020 | 1.006 | 1.012 | 0.998 | 0.998 |

`*` topk_indices 用 21:03 的重跑目录。mixed 的 P2/P3 在设备 4 复测为 0.924/0.933。

## 4. 契约

| 检查 | p37 | signed_torch | signed_tilelang | mixed |
|---|---|---|---|---|
| nonmonotone | pass | pass | pass | pass |
| unmasked_logical_width | pass | pass | pass | pass |
| negative_scores | fail | **pass** | **pass** | fail |

## 5. 失败与修复

- 无编译失败。
- `topk_indices` 首次端到端在 P3 的 `fp4_fake_quant` 同步报设备错误 507035；
  同候选组件与 P2 端到端通过。换设备 4 重跑 P2/P3 全过；回设备 3
  `--reuse-source --only topk_indices --all-cases` 全过。判定为设备瞬时故障，
  保留首次与重跑日志。

## 6. 结论与下一步

- 推荐提升 `mixed` 为交付：端到端 P2 −7.2%/−7.6%、P3 −5.9%/−6.6%，P1–P8 正确性全过。
- `topk_copy` / `topk_indices` 各约 −3%，可作为叠加项，但需先验证与 mixed 的 UB 布局不冲突。
- `score_unroll` 证伪；`topk_cap` 单独变慢，只有组合才兑现。
- `signed_tilelang` 已解决 ≤2048 负分数；更宽行仍需新方案。
- 证据：`runs/p38-develop/`（summary、raw、sources）、`ROUND_p38.md`。
