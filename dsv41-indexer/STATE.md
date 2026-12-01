# 状态

- 当前阶段：p33 完成——mask 修复、B>1 批处理、输出契约完备性（无效槽/offset/K%64/C=0）
- 当前交付：`delivery/indexer_fwd_v41.py`（sha256 `298b78e6…`）
- baseline 口径：`/home/w00933195/test.md` 的 P1–P8 性能代表 shape；baseline = ops-transformer 9.2.0 源码构建（li920，amortized 计时）
- 性能概况（P1–P8，ours/baseline ratio）：P1 0.44、P2 0.43、P3 0.37、P4 0.51、P5 0.61、P6 0.53、P7 0.77、P8 0.74
- 已支持：B>1（batched API）、无效槽 -1/-inf（kernel 内填尾）、offset、K 非 64 倍数、C=0
- 当前瓶颈：结构性——score 已近 cube 地板，topk 与 mask 各是独立一遍；CANN 为单 kernel score+topk 融合
- 在途作业：none
- 下一步：融合/隐藏 topk（p22–p32 已证明交织打断 K 预取流水、自动流水吃不下整块 topk、跨 AIV 合并直方图受限）

## 阻塞

none
