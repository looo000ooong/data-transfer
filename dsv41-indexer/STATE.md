# 状态

- 当前阶段：p41-develop 完成——Q 搬运修复与 M-split 验证
- 当前交付：`delivery/indexer_fwd_v41.py`（仍为 p37 = p36 + C1 + C3；未改交付）
- baseline 口径：`/home/w00933195/test.md` 的 P1–P8；ops-transformer 9.2.0 源码构建（li920，amortized）
- 交付性能（P1–P8 ours/baseline ratio，未变）：P1 0.70、P2 0.74、P3 0.63、P4 0.63、
  P5 0.64、P6 0.22（单次噪声，常态 ~0.85）、P7 0.87、P8 0.80
- 本轮结论（从 p40 B_fix 生成 5 个模块）：
  1. **`q_flat` 修复 P1 奇数行**：dense 独立参考 max_abs 4.6e-5，topk pass；
     P1 25.73 µs（CANN 21.48）。
  2. **`m_split_gm`**：Fixpipe `dual_dst=0b01`，每 AIV 读写自己的整行；
     P2 258.77 µs（−7.4% vs q_flat）、P3 518.17 µs（−6.4%），污染检查全过。
  3. **AIV 对屏障可移除**：nosync P2 256.45 / P3 514.10（−0.9% / −0.8%）。
  4. **`m_split_ub`**：每 AIV 在 UB 暂存 2 条完整行，去掉 GM 往返；
     P2 237.02 / P3 457.97 µs；对 gm −8.4% / −11.6%，对 q_flat −15.2% / −17.3%，
     对 CANN 1.087x / 1.166x。三者污染检查全过。
  5. **`scatter_indices`** 在 P4–P8 中性（−1.7%～+0.7%）。
  6. `p40/validate.py` 的 `mods["B_fix"]` 在 p41 变体集上 KeyError；
     用 `mods[names[0]]` shim 后继续（见 `ROUND_p41.md` §7）。
- 设备：主跑 `ASCEND_RT_VISIBLE_DEVICES=3`；M-split 扩展用 4。
- 下一步：`q_flat` 合入交付并重跑 P1–P8；`m_split_ub` 作为 P2/P3 融合路径候选，
  评估 UB 占用与更多 shape；decode 固定开销另开一轮。
