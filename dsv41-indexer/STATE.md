# 状态

- 当前阶段：p38-develop 完成——11 条候选的组件/端到端筛选
- 当前交付：`delivery/indexer_fwd_v41.py`（仍为 p37 = p36 + C1 + C3；本轮未改交付）
- baseline 口径：`/home/w00933195/test.md` 的 P1–P8；ops-transformer 9.2.0 源码构建（li920，amortized）
- 交付性能（P1–P8 ours/baseline ratio，未变）：P1 0.70、P2 0.74、P3 0.63、P4 0.63、
  P5 0.64、P6 0.22（单次噪声，常态 ~0.85）、P7 0.87、P8 0.80
- 本轮结论（候选/p37，端到端）：
  1. **mixed**（score FMA + topk 容量 2048 + 向量最大值 + 跳过冗余填充）：
     P2 −7.2%（复测 −7.6%）、P3 −5.9%（复测 −6.6%）；score 组件 −4.7%（P2），topk 组件 −10%。
  2. **topk_copy**（短搬运 + 部分向量边界 mask）：P2 −2.8%、P3 −3.4%；组件 −8.6%/−8.9%。
  3. **topk_indices**（int32 scatter）：P2 −2.9%、P3 −3.4%；组件 −3%。
  4. **score_unroll**（`T.unroll(h)`）：组件 +47%，端到端 P2 +28%/P3 +23%，回退。
  5. topk_cap 单独组件 +5%、端到端 +1%；topk_max/topk_fill 中性；topk_combined 把 copy 收益吃掉。
  6. **负分数（C2）在 ≤2048 宽度已解决**：signed_tilelang（有序位模式二分）与 signed_torch
     三条 contract 全过；p37 仍 fail。
- 设备：主跑 `ASCEND_RT_VISIBLE_DEVICES=3`；mixed/topk_indices 复测用 4。
  首次 topk_indices 端到端遇 507035 瞬时错误，重跑全过（详见 `ROUND_p38.md` §6）。
- 下一步：把 `mixed`（可叠加 `topk_copy` 的搬运收窄）提升为交付；随后再以 CANN 口径跑 P1–P8。
