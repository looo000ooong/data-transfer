# 状态

- 当前阶段：p36-develop 完成——score 跳过不可见 causal tile + topk 扫描收窄
- 当前交付：`delivery/indexer_fwd_v41.py`（p36）
- baseline 口径：`/home/w00933195/test.md` 的 P1–P8；ops-transformer 9.2.0 源码构建（li920，amortized）
- 性能概况（P1–P8，ours/baseline ratio）：P1 0.70–0.75、P2 0.74、P3 0.63、P4 0.77–0.93、
  P5 0.74–0.90、P6 0.61–1.16（噪声）、P7 0.86–0.96、P8 0.86–0.89
- 本轮改动：
  1. `_score_kernel_big` 增加 `use_vis`/`vis`，整块跳过不可见 `(b,kt,mc)`（P2/P3 score −35%）。
  2. topk `scan` 编译期开关：扫描缩到 `ceil(cl/64)`、只 mask 边界向量、rank 阈值改 `nvec*64-k`；
     只对 `S>1 且 n>=2048` 编译。
  3. 修复 topk 在 `cl<k` 时 `cp-k` uint16 回绕（既有 bug，P2/P3 大量行受影响）。
  4. 修复 batched `apply_mask=False` 补齐列被 topk 选中的边界 bug。
- 当前瓶颈：P2/P3 score 的 **fixpipe**（skip 后 132.6/255.3µs，已超过 cube 113.5/227.0）；
  topk 仍 135/259µs。
- 下一步：见 `TODO.md`（score epilogue 重叠、topk 行间双缓冲、负分数行、融合）。
