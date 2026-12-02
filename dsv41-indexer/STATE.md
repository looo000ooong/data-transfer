# 状态

- 当前阶段：p40-develop 完成——显式 offset 与 CV 流水
- 当前交付：`delivery/indexer_fwd_v41.py`（仍为 p37 = p36 + C1 + C3；未改交付）
- baseline 口径：`/home/w00933195/test.md` 的 P1–P8；ops-transformer 9.2.0 源码构建（li920，amortized）
- 交付性能（P1–P8 ours/baseline ratio，未变）：P1 0.70、P2 0.74、P3 0.63、P4 0.63、
  P5 0.64、P6 0.22（单次噪声，常态 ~0.85）、P7 0.87、P8 0.80
- 本轮结论（B_fix = p39 融合基准，C_offset = 加 `enable_offset`）：
  1. **C_offset 成功 lowering**（本机 TileLang `f31c019d`）：score(`kt`) stage 1、
     topk(`rnd`) stage 2，slot 循环展开为 4 次，索引错开 `slot-1`/`slot-2`。
  2. **正确性通过**：P2/P3 的 C_offset pass（含 3 次 NaN 污染 scratch）；P4–P8 pass。
  3. **性能中性**：P2 279.12→279.77 µs（+0.24%）、P3 552.19→550.63 µs（−0.28%）。
     只有 `k_l1` 双缓冲；AIV 执行顺序未变，offset 只平移下标，没有新增重叠。
  4. **P1 暴露既有 score 奇数行 bug**：P1（n=256，mixed 回退）奇数行 dense=0，
     p37 交付同样复现；p38/p39 的自指参考一直掩盖它。
  5. InsertSync 未拒绝，但告警 `flag MTE3->MTE2: reverse ordering too loose to bound
     flag reuse`；显式 mode-1 AIV 对屏障保留。
- 设备：`ASCEND_RT_VISIBLE_DEVICES=3`。
- 下一步：优先修 score kernel 奇数行 bug；offset 路线若要继续，需把 `a_ub`/`lg`/`ob`
  也做成多缓冲，并让 topk 与下一组 epilogue 真正交错。
