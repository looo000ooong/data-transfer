# 节点结果：fixpipe 根因排查 + blk256 补齐（未采用）——真地板是 cube 397（91% MFU）

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p25-develop
- node: develop
- operation: experiment
- task: 对话内（用户要求攻 fixpipe，按 p24 建议的 blk256+补齐方向）
- record_revision: 1
- status: completed
- updated_at: 2026-11-30T11:55:00+08:00
- accuracy_status: n/a
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 目的

p24 发现 score 是 fixpipe 绑定（448µs），提出「blk256 拿 fixpipe 246 + lg 补齐 1KB stride 避免
512B epilogue 惩罚」的方向。本节点实测该方向，并用纯 gemm+dual_copy 微基准定位真地板。

## 纯 gemm+dual_copy 微基准（`probe_fixpipe`，m1024 n16384，µs）

| blk | cube | **fixpipe** | mte2 | wall | fixpipe 带宽 |
| --- | --- | --- | --- | --- | --- |
| 512 | 397 | **383** | 320 | 495 | 5.5 TB/s |
| 256 | 397 | **246** | 351 | 473 | 8.5 TB/s |

- fixpipe 体积 = m·n·h·4B = **2 GB**（q·k 全量，relu 前必须搬）。
- **blk256 的 fixpipe 确实快 1.56x**（246 vs 383），但 wall 只从 495→473，因为 **cube 397 成为绑定**。

## 完整 score（row-outer 4 行/K tile + 补齐 lg，`probe_rowouter2_pad`，µs）

| 配置 | µs |
| --- | --- |
| blk512 pad256（无补齐，对照） | 513.0 |
| blk256 pad256（目标） | **690.9** |
| blk256 pad128（512B stride 对照） | 692.8 |

- **blk256 补齐反而更差（690 vs 513）**：blk256 把 K tile 数 32→64，迭代开销翻倍，
  且 epilogue 在 blk512 能藏在 cube 下（513−495=18µs），blk256 藏不住（690−473=217µs）。
- 补齐（pad256 vs pad128）几乎无差（690.9 vs 692.8）→ 惩罚不是行 stride，是迭代数。
- 拆分 dual_copy 拿 blk256 效率会破坏 N-split 列映射，不可行。

## 结论：真地板是 cube 397（91.5% MFU），不是 fixpipe

- GEMM = 2·m·n·h·d = 137 GFLOP / 397µs = **346 TFLOPS = 91.5% MFU**（bf16 峰值 378）。cube 基本压不动。
- score 墙 513 = gemm+dual_copy 495 + epilogue 18（已隐藏）；495 = cube 397 + ~98 暴露（cube/fixpipe 非完全重叠）。
- **score 地板 ~495–513**；fixpipe 383 已在 cube 397 之下，不是瓶颈。
- 融合 kernel 地板 = max(cube 397, epilogue 354 + topk 113) = **467**。要到 467 必须把 topk 的
  113µs 塞进 score 的 AIV 空等（~126µs），即把 topk(上一组) 分块交错进 kt 循环——深度软件流水，
  大重写。

## 决定

- ① blk256+补齐 方向失败，不采用。
- fixpipe 已不是瓶颈；cube 近峰值。保留 C10（611µs）。
- 唯一剩余路径：topk 交错进 score 的 AIV 空等（目标 ~467，1.07x CANN），大重写、高风险。
