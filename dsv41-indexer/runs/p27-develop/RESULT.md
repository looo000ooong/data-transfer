# 节点结果：三点穿刺 + roofline——真瓶颈是 UB 带宽(470µs)，topk 没藏进 AIV 空等

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p27-develop
- node: develop
- operation: experiment
- task: 对话内（用户要求穿刺 epilogue / topk / idle 三点，定位完美掩盖失败的真因）
- record_revision: 1
- status: completed
- updated_at: 2026-11-30T14:40:00+08:00
- accuracy_status: n/a
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 目的

p24–p26 已知融合 kernel（613µs）打平，但没定位「完美掩盖为何失败」。本节点对三点各做消融
（epilogue 去 relu / 只读；score-only vs fused），用 msprof 拿 AIV 的 vec/idle/scalar/mte2 拆解。

## 消融（`probe_rowouter2` 变体，m1024 n16384，µs）

| 变体 | cube | fixpipe | aiv | aiv_vec | **idle** | scal | 墙 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| score-only 完整 epilogue | 397 | **471** | 506 | 372 | **123** | 7.6 | 513 |
| score-only 去 relu | 397 | 476 | 509 | 346 | 153 | 7.3 | ~516 |
| score-only 只读(vld+vadd) | 397 | 501 | 526 | 71 | 442 | 6.7 | ~529 |
| **fused(score+topk)** | 397 | 468 | **601** | **467** | **97** | 16 | 613 |

## 三点结论

**① epilogue 不是瓶颈，被 fixpipe 藏住。** 去 relu 只让 vec 372→346（relu 26µs）。真正长的是
**fixpipe 471**（aiv 506 ≈ fixpipe + 开销）。关键：**fixpipe 带 epilogue 471 vs 不带(p25 微基准)383**
——epilogue 读 lg(2GB,UB) 与 fixpipe 写 lg(2GB,UB) **抢 UB 带宽**，把 fixpipe 从 383 顶到 471。

**② topk 完全没藏，直接加在 AIV。** score-only vec 372/idle 123 → fused vec 467/idle 97：topk 加
**vec +95**，只填 26µs idle，净 +95 → aiv 506→601。

**③ idle 97–123µs = AIV 等 fixpipe。** score-only 里 epilogue(372) < fixpipe(471)，AIV 空等 123µs
等 fixpipe。这段正是 topk(95µs) 该去的地方，但 topk 是 score 之后的独立阶段，没进。

## 真实 roofline：UB 带宽（不是 cube）

- UB 流量 = **4GB**（fixpipe 写 lg 2GB + epilogue 读 lg 2GB）。
- 4GB / 8.5 TB/s（blk256 实测 UB 峰值）= **470µs**。**实测 fixpipe 471 ≈ 地板 → 到 UB roofline 了。**
- cube 397 = 91.5% MFU，也到峰值。**cube 和 UB 都到峰值**，不是它们的问题。
- 修正 p25：地板不是 cube 397，是 **UB 带宽 470**（带 epilogue 的 fixpipe 471）。

## 完美掩盖失败的真因

墙 613 = UB 地板 470 + topk 没藏(95) + 开销。若 topk 的 95µs 藏进 AIV 等 fixpipe 的 123µs 空等，
aiv 停在 ~503，墙 = max(fixpipe 468, 503) ≈ **503µs**（1.22x）。但即便完美也只能 ~470–503，
**和 CANN(500) 打平**——CANN 同样受 UB 带宽约束。

## 决定

- 大 shape 物理上限 = UB 带宽地板 ~470µs（已到 roofline）；当前 613 的差距 100% 来自 topk 没藏进空等。
- 唯一可回收：把 topk 填进 AIV 等 fixpipe 的空等（跨组 pass 流水）。上限 ~503（≈ 打平 CANN，非反超）。
- 保留 C10（611µs）；是否投入跨组流水大重写待定。
