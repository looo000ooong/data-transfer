# dsv41-indexer 优化 TODO

按收益/风险排序。当前交付：`delivery/indexer_fwd_v41.py`（p37，P1–P8 0.63–0.87x）。
p38 已筛出可提升的候选，但交付尚未更新。

## 待做

1. **提升 mixed 为交付（最高优先）**
   - mixed = score epilogue 的 `vaxpy` + topk `cap=min(CAP,n)`（n=2048 时 2048）
     + 逐 lane 最大值 + 跳过 `cl>K` 时的冗余尾部填充。
   - 端到端 P2 −7.2%/−7.6%、P3 −5.9%/−6.6%（两卡复现）；P1–P8 正确性全过；
     topk 组件边界（cl=0/1/63/64/65/511/512/513/2047/2048）全过；
     contract nonmonotone/unmasked pass，negative fail（与 p37 相同）。
   - 提升后需以 CANN 口径重跑 P1–P8，确认不是只在 p37 相对口径上变快。
   - 可选叠加 `topk_copy` 的短搬运（组件 −9%，端到端 −3%），但需确认与 mixed 的
     UB 布局不冲突（topk_combined 证明简单叠加会互相抵消）。

2. **C2 负分数（正确性）**
   - p38 的 `signed_tilelang` 已在宽度 ≤2048 解决：有序 FP32 位模式二分找第 K 大阈值，
     再按索引输出并限制等值配额；contract 三条全过。
   - 限制：标量扫描，仅适合驻 UB 的短行；更宽的行仍走原路径。
   - 方向：把位模式阈值查找向量化，或对宽行用独立 reduce kernel 求阈值。

3. **解释 mixed 的非线性收益**
   - 单项 topk_cap +5%、topk_max 0、topk_fill 0，组合后 topk 组件 −10%。
   - 需要 msprof 的 UB 占用/带宽（Vec/MTE2）确认是布局/对齐还是少了 barrier。
   - 若确认是 cap 缩小带来的 UB 布局收益，可单独调 cap 而不改算法。

4. **topk 行间双缓冲**
   - p35 探针 copy-only 占 topk 24–29%；topk_copy 已把 copy 缩到可见长度，剩余空间更小。
   - 需先确认下一行 MTE2 与当前行 Vec 的实际重叠。

5. **score + topk 融合**
   - 仍是唯一可能同时消掉 topk 一遍和 epilogue 暴露的方向；历史 p22–p32 已证伪多条路。

## 已完成

- p33：mask kernel 重写、B>1 批处理、无效槽/offset/K%64/C=0。
- p34：mask 融进 topk、topk 按可见长度扫描、mask kernel 56 blocks、masked-vsts 确定性修复。
- p35：topk 平凡快路径（n<=1024 且 cl<=K），P1 0.62→0.80。
- p36：score 跳过不可见 causal tile（P2/P3 score −35%）；topk 扫描收窄到 ceil(cl/64)；
  修复 topk `cl<k` 的 uint16 回绕；修复 batched 补齐列 bug。
- p37：A/B 组件验证（端到端不变，定位 AIV 瓶颈）；C1 逻辑宽度、C3 组最大值进交付。
- p38：11 条候选筛选；mixed/topk_copy/topk_indices 端到端 −3%～−7%；signed_tilelang 解决
  ≤2048 负分数；score_unroll 证伪。
