# p42 RESULT — CV 串行诊断

工作机 162，TileLang f31c019d，ASCEND_RT_VISIBLE_DEVICES=3。

## 审计（audit.py，runs/p40-develop/lowering.tar.gz）

- B_fix / C_offset 的 `tl.manual_multi_buffer` 均为 `{k_l1.data: 2}`；
  `acc0/acc1`、`lg0/lg1` 是静态两份计算区，不是跨组 C→V 双槽。
- C_offset AIC 分支 `kernel.asc:284-304`：每个 slot 先跑 `rnd<2`，只有 5 条本核
  `asc_sync()`（空 top-k），之后才是 Q DMA + GEMM。
- `kernel.asc:315-344`：Cube 在 GEMM 前等 `PIPE_FIX -> PIPE_M`；Fixpipe 写 UB 前
  等两个 AIV 返还槽位；AIV 消费完才返还 free flag。

## 隔离 AIC 空 top-k 循环：三种写法均被编译器拒绝

1. `C_offset_v.py`：仅用 `T.Vector()` 包 top-k。
   `codegen_source_base.cc AllocVarID`：`dup sid`。
2. `C_offset_mk.py`：`T.MixedKernel` + `T.Vector()`。同样 `dup sid`。
   根因：`src/ascend/ir.cc:458` 的 `Vector()` 无条件 `Var("sid")`，
   而 `MixedKernelLaunch`（`ir.cc:37`）已绑定一个 `sid`。
3. `C_offset_explicit.py`：完整显式 `T.Cube()` / `T.Vector()`。
   - flags 直接放 Vector 内：`materialize_schedule_units.cc:255`
     `Inter-core synchronization inside T.Task must be the task's only statement`。
   - 包进 `T.Task()`：`materialize_schedule_units.cc:238` `Nested T.Task`。
   - flags 移到 kernel 层：`Cannot assign scalar task because it accesses
     incompatible core-local memories on both Vector (UB) and Cube (L1/L0)`。
     原因是 `T.dual_copy(acc, lg)` 的 `lg` 是 `shared.dyn`（UB），与 L1/L0 同任务。
   - 显式帧的正确用法要求 `TL_ENABLE_AUTO_SCHEDULE=False`（见
     `testing/ascend/language/test_tilelang_ascend_nd2nz_scatter.py`），
     即需要手写全部 AIC<->AIV 同步，工作量与风险都大。

## 结论

- 空 top-k 循环不是瓶颈：p40 的 offset A/B 已测 P2 +0.24%、P3 -0.28%。
  隔离它需要 manual 模式或改编译器，收益不抵成本。
- 真正的剩余成本是 AIV 向量工作量（E15 已定位）。用 p41 最优候选 m_split_ub
  对照 E14 的组件计时：
  - P2：score-only 166.9 + topk-only 135.0 = 301.9；融合 237.02。
    被隐藏的 topk = 64.9 us（48%），仍暴露 70.1 us（52%）。
  - P3：score-only 346.0 + topk-only 258.8 = 604.8；融合 457.97。
    被隐藏 = 146.8 us（57%），仍暴露 112.0 us（43%）。
- 因此 Fixpipe 反压只是表象；加 2 个 C→V 槽也受 L0C 预算限制：
  两个累加器各 128 KiB，整组翻倍即 512 KiB > 256 KiB 可用。要做只能先把
  结果 tile 从 64x512 缩到 64x256（每累加器 64 KiB，2 版本 x 2 累加器 = 256 KiB）。
- 本轮没有落地新候选；当前最优仍是 p41 `m_split_ub`：
  P2 237.02 us（CANN 218.03，1.087x）、P3 457.97 us（CANN 392.93，1.166x）。

## 产物

- `sources/`：C_offset_v.py、C_offset_mk.py、C_offset_explicit.py
- `raw/`：audit.txt、三份 lower 日志
- `lowering/`：C_offset_v / C_offset_mk 的 AutoSchedule / InsertSync /
  MaterializeMultiBuffer / LowerScheduledTIR IR
