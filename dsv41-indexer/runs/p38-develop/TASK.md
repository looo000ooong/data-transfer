# 任务：p38-develop — 11 条候选的组件/端到端筛选

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- project_id: dsv41-indexer
- run_id: p38-develop
- node: develop
- operation: implement-and-validate
- parent_candidate: runs/p37-develop/attempts/a3-contract/CANDIDATE.py
- record_revision: 1
<!-- harness-metadata -->

## 来源

`todo/p38/README.md`（用户提供）。`run.py` 从 Git `487001e` 生成 p37 控制组与 11 份
可独立修改的完整算子源码，逐候选跑 P2/P3 组件探针与 P1–P8 端到端；两个 signed 候选
只跑 contract。

## 假设

- score：`vaxpy` 替换 `vadd+vmuls`；展开 32 head 归约。
- topk：2048 列扫描时候选容量收到 2048；逐 lane 最大值；跳过 `cl>K` 的尾部填充；
  int32 scatter；短搬运 + 部分向量边界 mask；以及若干组合。
- signed：torch topk 作为独立对照；TileLang 用有序 FP32 位模式二分找第 K 大阈值。

## 验收

- 组件 P50/P90 与正确性；端到端 P1–P8 交替计时（同输入、计时外准备）。
- contract 三条（nonmonotone / unmasked_logical_width / negative_scores）。
- 失败候选在 `sources/<候选>.py` 上修复后同目录重跑；回传 summary、日志、源码与首个错误。
