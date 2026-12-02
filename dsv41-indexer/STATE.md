# 状态

- 当前阶段：p39-develop 完成——融合 score+topk 的 B/C 实验与竞态修复
- 当前交付：`delivery/indexer_fwd_v41.py`（仍为 p37 = p36 + C1 + C3；未改交付）
- baseline 口径：`/home/w00933195/test.md` 的 P1–P8；ops-transformer 9.2.0 源码构建（li920，amortized）
- 交付性能（P1–P8 ours/baseline ratio，未变）：P1 0.70、P2 0.74、P3 0.63、P4 0.63、
  P5 0.64、P6 0.22（单次噪声，常态 ~0.85）、P7 0.87、P8 0.80
- 本轮结论（A = p38 mixed，B/C = 融合）：
  1. **B/C 正确且更快**：独立 torch 参考 P2/P3 全 0 坏行；P2 356→274 µs（−23%）、
     P3 625→544 µs（−13%）。
  2. **原始 B/C 有 AIV0/AIV1 竞态**：score 按列分写、topk 按整行读，`PIPE_ALL`
     只同步本核；poison scratch 连跑 6 次出现 0–9 个坏行。
     修复 = `ascend_cross_core_set/wait_flag(1, "PIPE_MTE3"/"PIPE_MTE2", 0)`
     （subblock 屏障），修复后 6/6 次 0 坏行；代价 P2 +1.0%、P3 +1.2%。
  3. **C 的 `T.Pipelined(2)` 是 no-op**：B/C 的 `device_kernel.asc` 逐字节相同。
  4. p38 `e2e.py` 判 B/C 错，是参考 A 的 `_score_kernel_big` 奇数行 bug；
     p37/p38 交付同样存在，需修参考或修交付。
- 设备：`ASCEND_RT_VISIBLE_DEVICES=3/4`；本轮 507035 瞬时错误更频繁
  （含纯 torch 的 `fp4_fake_quant`），换卡重跑即可。
- 仿真：未完成；手动包 `/home/w00933195/p39-sim.tar.gz`（见 `ROUND_p39.md` §7）。
- 下一步：修 A 的奇数行 bug / 换独立参考后重跑 B/C 的 P1–P8；
  再决定 `mixed` 是否提升交付、B/C 是否作为 P2/P3 融合路径。
