# dsv41-indexer 优化 TODO

按收益/风险排序。当前交付：`delivery/indexer_fwd_v41.py`（p35，P1–P8 0.48–0.91x）。

## 待做

1. **topk 行间流水（双缓冲 a_ub）**
   - 现状：topk 每行 `T.copy(logits[row,0:n], a_ub)` → barrier → 三遍扫描，串行。
   - 探针：copy-only 占 topk 的 24–29%（P2 42µs、P3 67µs）。
   - 做法：`T.Pipelined(rows, num_stages=2)` + 2 份 a_ub，隐藏下一行的 GM 载入。
   - 限制：n=32768 时 2×128KB > UB 253KB，需 `n<=16384` 才启用；P1–P3 可用。
   - 风险：每行 barrier 与运行时扫描边界可能阻止流水；需实测。

2. **P2/P3 score 结构优化**
   - 现状：score 249.6/525.1µs，地板 182/363（1.37x/1.45x）。
   - 已扫尽：blk_n=512/qg=2 最优；blk_n=1024/qg=1 慢 25–30%；blk_n=256 更差；
     num_stages=2 最优（3/4 无收益）；mchunks 已近最优（mc=32 仅快 1–4%）。
   - 剩余：epilogue（relu+weighted sum，~166µs）与 cube（182µs）重叠不充分，
     n=2048 时约 67µs 暴露。需要改 kernel 结构（例如 epilogue 与下一 K tile 的
     gemm 显式重叠），属中等风险重构。

3. **score + topk 融合（单 kernel）**
   - 理论收益最大（可同时消掉 topk 一遍和 epilogue 暴露）。
   - 历史 p22–p32 已证伪多条路：交织 topk 打断 K 预取流水（846 vs 613）、
     拍平循环失败、跨 AIV 合并直方图受限。
   - 只有做「单 kernel 三 pipe 重叠（cube/fixpipe/topk）」才有机会，属大工程。

4. **decode topk（P4–P8）**
   - 现状：topk 11–18µs，cl=C 无法用可见长度剪枝。
   - 空间有限；除非融合，否则不建议。

## 已完成

- p33：mask kernel 重写、B>1 批处理、无效槽/offset/K%64/C=0。
- p34：mask 融进 topk、topk 按可见长度扫描、mask kernel 56 blocks、
  修复 masked-vsts 全 false 的确定性问题。
- p35：topk 平凡快路径（n<=1024 且 cl<=K），P1 0.62→0.80。
