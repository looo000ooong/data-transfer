# p42 轮次：多缓冲与 CV 串行诊断

来源：`todo/p42/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=3`。本轮基于 p40 `lowering.tar.gz` 复核设备代码，
并尝试 README 的三步单变量实验。

## 1. 结论先行

1. **AIC 空 top-k 循环不是瓶颈。** p40 的 `enable_offset` A/B 已测
   P2 +0.24%、P3 −0.28%；本轮进一步确认该循环只有每 slot 5 条本核
   `asc_sync()`，无数据计算。
2. **隔离它被编译器挡住，不建议继续投入。** 三种写法全部 lower 失败
   （`dup sid` / cross-core sync 校验 / Cube 标量任务跨 UB+L1），
   显式帧要求 `TL_ENABLE_AUTO_SCHEDULE=False`，需手写全部跨核同步。
3. **剩余成本是 AIV 向量工作量，不是 Fixpipe。** 用 p41 最优候选
   `m_split_ub` 对照 E14 组件计时：P2 融合 237.02 vs score-only 166.9，
   topk 仍有 70.1 µs（52%）暴露；P3 融合 457.97 vs 346.0，topk 仍有
   112.0 µs（43%）暴露。即约一半 topk 未被隐藏。
4. **2 个 C→V 结果槽受 L0C 预算限制。** 两个累加器各 128 KiB，整组翻倍
   即 512 KiB > 256 KiB；要做只能先把结果 tile 从 64x512 缩到 64x256。
5. **本轮无新候选落地。** 当前最优仍是 p41 `m_split_ub`：
   P2 237.02 µs（CANN 218.03，1.087x）、P3 457.97 µs（CANN 392.93，1.166x）。

## 2. 审计结果

`python todo/p42/audit.py runs/p40-develop/lowering.tar.gz`：

- `B_fix` / `C_offset` 的 `tl.manual_multi_buffer` 均为 `{k_l1.data: 2}`。
  `acc0/acc1`、`lg0/lg1` 是静态两份计算区，每组复用，不是跨组 C→V 双槽。
- `C_offset/kernel.asc:284-304`（AIC）：每个 slot 先跑 `rnd<2`，循环体只有
  5 条 `asc_sync()`，之后才是 Q DMA + GEMM。
- `C_offset/kernel.asc:315-344`（Cube）：GEMM 前等 `PIPE_FIX -> PIPE_M`；
  Fixpipe 写 UB 前等两个 AIV 返还槽位；AIV 消费完才返还 free flag。

## 3. 隔离 AIC 空 top-k 循环的三种尝试

| 候选 | 写法 | 结果 | 错误 |
|---|---|---|---|
| `C_offset_v.py` | 仅 `T.Vector()` 包 top-k | lower 失败 | `codegen_source_base.cc AllocVarID: dup sid` |
| `C_offset_mk.py` | `T.MixedKernel` + `T.Vector()` | lower 失败 | 同样 `dup sid` |
| `C_offset_explicit.py` | 完整显式 `T.Cube()` / `T.Vector()` | lower 失败 | 见下 |

`dup sid` 根因：`src/ascend/ir.cc:458` 的 `Vector()` 无条件 `Var("sid")`，
而 `MixedKernelLaunch`（`ir.cc:37`）已绑定一个 `sid`。`T.Kernel` + `T.Vector()`
不冲突，但 auto-schedule 也会物化一个 `sid`。

显式版本的三个连续错误：

1. flags 直接放 `T.Vector()` 内：
   `materialize_schedule_units.cc:255`
   `Inter-core synchronization inside T.Task must be the task's only statement`。
2. 把 flags 包进 `T.Task()`：
   `materialize_schedule_units.cc:238` `Nested T.Task regions are not supported`。
3. 把 flags 移到 kernel 层：
   `Cannot assign scalar task because it accesses incompatible core-local
   memories on both Vector (UB) and Cube (L1/L0)`。
   原因是 `T.dual_copy(acc, lg)` 的 `lg` 是 `shared.dyn`（UB），与 L1/L0 落在同一任务。

显式帧的正确用法要求 `TL_ENABLE_AUTO_SCHEDULE=False`（参见
`testing/ascend/language/test_tilelang_ascend_nd2nz_scatter.py`），
即需要手写全部 AIC↔AIV 同步与流水，工作量与风险都大，本轮不展开。

> 注：p43 已作废本节用组件时间相减得到的 topk 暴露比例——组件与融合的布局、
> 工作分配、版本不同，不能相减。见 `ROUND_p43.md`。

## 4. 为什么空循环不是瓶颈：与组件计时对照

E14 的组件计时（中位 µs）：

| case | score-only | topk-only | 串行和 | 融合 m_split_ub | 暴露的 topk | 隐藏比例 |
|---|---|---|---|---|---|---|
| P2 | 166.9 | 135.0 | 301.9 | 237.02 | 70.1（52%） | 48% |
| P3 | 346.0 | 258.8 | 604.8 | 457.97 | 112.0（43%） | 57% |

- 融合确实隐藏了约一半 topk，但另一半仍串行在关键路径上。
- E15 已定位全流程临界路径是 **AIV 向量工作量**（score epilogue + topk 扫描），
  不是 Cube/Fixpipe/MTE2。因此继续压 AIC 空循环或 Fixpipe 等待不会改变墙钟。

## 5. 结果通道双槽的容量核算

- 当前每组两个 L0C 累加器 `acc0/acc1`，各 64x512 fp32 = 128 KiB，
  合计 256 KiB，已用满 L0C（256 KiB）。
- 若给结果通道做 2 个版本：2 累加器 x 2 版本 x 128 KiB = 512 KiB，超预算。
- 可行前提：结果 tile 从 64x512 缩到 64x256（每累加器 64 KiB），
  则 2 x 2 x 64 KiB = 256 KiB，刚好占满；但 tile 变小会增加 GEMM 次数与
  Fixpipe 次数，需重新测。

## 6. P1–P8 比值现状（两套口径）

本轮没有改动 kernel，因此没有新的 P1–P8 数据。当前存在两套口径，不能直接拼成一行。

### 6.1 融合候选（p41/p42 变体集，基于 p40 B_fix）

| shape | ours p50 (µs) | CANN (µs) | 性能比 (CANN/ours) |
|---|---|---|---|
| P1 (q_flat) | 25.73 | 21.48 | 0.83 |
| P2 (m_split_ub) | 237.02 | 218.03 | 0.92 |
| P3 (m_split_ub) | 457.97 | 392.93 | 0.86 |
| P4 (scatter) | 42.14 | 13.27 | 0.31 |
| P5 (scatter) | 44.43 | 15.16 | 0.34 |
| P6 (scatter) | 29.66 | 20.18 | 0.68 |
| P7 (scatter) | 22.50 | 22.83 | 1.02 |
| P8 (scatter) | 22.60 | 20.90 | 0.92 |

### 6.2 交付模块（p37，仍是当前 `delivery/indexer_fwd_v41.py`）

交付口径的比值仍是 p36/p37 的：P1 0.70、P2 0.74、P3 0.63、P4 0.63、
P5 0.64、P6 ~0.85（单次曾 0.22，噪声）、P7 0.87、P8 0.80。

### 6.3 为什么不能混用

- p41 变体集是从 p40 `B_fix` 生成的融合模块，只针对 P2/P3 做了 M-split/UB；
  它的 P1 和 P4–P8 路径没有 p37 交付里的 decode 快路径，所以 P4/P5 性能比只有
  0.31 / 0.34，而交付是 0.63 / 0.64。
- P1 交付的 0.70 不可信：p40 已证明交付在 P1 有奇数行 dense=0 的 bug；
  `q_flat` 修好后 P1 是 25.73 µs（0.83），但 `q_flat` 尚未合入交付。
- 因此「现在 8 个 shape 的比值」没有单一答案：P2/P3 用融合候选
  （0.92 / 0.86），其余 shape 仍以交付为准。要统一口径，需要把 `q_flat`
  合入交付并重跑 P1–P8。

## 7. 建议（p43）

1. 不再追 AIC 空循环 / Fixpipe 反压；它们不是关键路径。
2. 直接压 AIV 向量工作量：topk 扫描（histogram + refinement）或 score epilogue
   的指令数；这是唯一能缩小 P2/P3 差距的方向。
3. 若确实要试双槽：先把结果 tile 缩到 64x256，验证 L0C 用量与 GEMM/Fixpipe
   次数增加后的净收益。
4. 编译器若要支持 MixedKernel + `T.Vector()`，需让 `VectorFrame` 复用已有的
   `sid`，而不是无条件新建。

## 8. 产物

- `runs/p42-develop/sources/`：C_offset_v.py、C_offset_mk.py、C_offset_explicit.py
- `runs/p42-develop/raw/`：audit.txt、三份 lower 日志
- `runs/p42-develop/lowering/`：C_offset_v / C_offset_mk 的
  AutoSchedule / InsertSync / MaterializeMultiBuffer / LowerScheduledTIR
- `runs/p42-develop/RESULT.md`、`summary.json`
