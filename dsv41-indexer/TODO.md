# dsv41-indexer 优化 TODO

按收益/风险排序。当前交付：`delivery/indexer_fwd_v41.py`（p36，P1–P8 0.63–0.96x，
P6 单次噪声大）。

## 待做

1. **score epilogue / fixpipe 与下一 K tile 重叠**
   - skip 后 AIC 瓶颈从 cube 变成 fixpipe：P2 132.6 vs cube 113.5；P3 255.3 vs 227.0（µs）。
   - 现状：每个 `(kt, mc)` 任务内 gemm→dual_copy→SIMD epilogue→输出，epilogue 与下一
     gemm 重叠不充分。
   - 做法：在 `T.Pipelined` 内显式让 epilogue 与下一组的 gemm 并行（双 acc 已有，
     需要把 epilogue 放到下一个 gemm 之后/之前重排），或增大 gpc 让流水更深。
   - 风险：中等；需保持 28 AIC 的负载均衡。

2. **topk 行间双缓冲（流水）**
   - 现状：topk 每行 `T.copy(logits[row,0:n], a_ub)` → barrier → 三遍扫描，串行。
   - p35 探针：copy-only 占 topk 的 24–29%（P2 42µs、P3 67µs）。
   - 做法：`T.Pipelined(rows, num_stages=2)` + 2 份 `a_ub`，隐藏下一行 GM 载入。
   - 限制：n=32768 时 2×128KB > UB 253KB，需 `n<=16384`；P1–P3 可用。
   - 风险：每行 barrier 与运行时扫描边界可能阻止流水；需实测。

3. **负分数行（正确性）**
   - `max<0` 时 `s=127/max` 为负，直方图反序，top-k 顺序错误；padding 测试里
     `nvalid=995` 而非 1024 即此问题。
   - 真实 harness 的 score=relu·正权重，未触发；但通用接口应支持。
   - 做法：pass1 同时求 min，`s=127/(max-min)`，bin 用 `(x-min)*s`，lo/hi 加 min。
   - 风险：低–中；只影响负分数输入。

4. **score + topk 融合（单 kernel）**
   - 理论收益最大（可同时消掉 topk 一遍和 epilogue 暴露）。
   - 历史 p22–p32 已证伪多条路：交织 topk 打断 K 预取流水（846 vs 613）、
     拍平循环失败、跨 AIV 合并直方图受限。
   - 只有做「单 kernel 三 pipe 重叠（cube/fixpipe/topk）」才有机会，属大工程。

5. **decode topk（P4–P8）**
   - 现状：topk 10–12µs，cl=C 无法用可见长度剪枝。
   - 空间有限；除非融合，否则不建议。

## 已完成

- p33：mask kernel 重写、B>1 批处理、无效槽/offset/K%64/C=0。
- p34：mask 融进 topk、topk 按可见长度扫描、mask kernel 56 blocks、
  修复 masked-vsts 全 false 的确定性问题。
- p35：topk 平凡快路径（n<=1024 且 cl<=K），P1 0.62→0.80。
- p36：score 跳过不可见 causal tile（P2/P3 score −35%）；topk 扫描收窄到 ceil(cl/64)；
  修复 topk `cl<k` 的 uint16 回绕（既有正确性 bug）；修复 batched 补齐列 bug。
