# dsv41-indexer 优化 TODO

按收益/风险排序。当前交付：`delivery/indexer_fwd_v41.py`（p37，P1–P8 0.63–0.87x）。

## 待做

1. **降 AIV 向量工作量（全流程真正瓶颈）**
   - p37 证明：score 的 Cube/Fixpipe 重叠（B）和 topk 的 MTE2 收窄（A）都不改变端到端；
     临界路径是 score epilogue（relu+weighted sum，h=32 归约）与 topk 扫描的 AIV 指令量。
   - 方向：epilogue 换更省指令的归约形式；topk 的直方图/compaction 再减一遍；
     或把部分 AIV 工作搬到 Cube/Fixpipe 空闲时。
   - 验收：以 `bench_spec` 端到端为准，而不是组件 probe。

2. **C2 负分数行（正确性）**
   - `max<0` 时 `s=127/max` 为负、直方图反序。
   - 已试 `(x-min)*127/(max-min)`，bisheng 报 `Unsupported scalar instruction in AIV loop`
     （min 归约在 AIV 循环内不被支持）。见 `runs/p37-develop/attempts/a3-contract/negative_min_variant.py`。
   - 方向：单独一个 reduce kernel 求行 min；或 host 端分块；或换不依赖 min 的单调映射。
   - 真实 harness 的 score=relu·正权重，不触发。

3. **A 的 topk 搬运收窄是否进交付**
   - 组件 −13%、端到端中性；减少 HBM/UB 流量。可在更大 n 或 AIV 更忙时兑现。
   - 目前只作为候选保留在 `runs/p37-develop/attempts/a1-topk-copy/`。

4. **topk 行间双缓冲**
   - p35 探针 copy-only 占 topk 24–29%；但 A 已把 copy 缩到可见长度，剩余空间更小。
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
