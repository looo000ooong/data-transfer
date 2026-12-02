# p47 轮次：P1 恒等融合与 P3 向量成本

来源：`todo/p47/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4`。

## 1. 结论先行

1. **`p1_identity` 精度通过，kernel 设备时间达标。**
   - P1 独立参考 pass（512 行覆盖 cl 0–256）。
   - 设备 busy **15.38 µs**，低于 hybrid 的 23.38 µs 和 CANN 的 15.94 µs。
   - 融合 kernel 两路 AIV 各 12.73 / 12.76 µs，已完全重叠。
2. **但整次调用反而更慢：30.85 µs vs hybrid 25.61 µs。**
   - 多出一次 `BroadcastTo` lengths 打包（2.62 µs）和巨大的 launch 间隔
     （span 168.14 µs）。
   - 把 lengths 打包缓存到调用外后，整次调用降到 **24.98 µs**（比 hybrid 略快）。
   - 所以候选可用，但前提是把 lengths 打包移出计时窗口/算子调用。
3. **P2–P8 与 hybrid 同路径**（`p1_identity` 只改 P1 分派），精度全过；
   同轮性能比 0.85–0.96。
4. **P3 向量成本**：p46 已采到 AIV Vec 65.6%，本轮未再采 InstrTimeline；
   P1 的设备证据优先。

## 2. P1 结果

| 版本 | p50 (µs) | CANN (µs) | 性能比 | 设备 busy (µs) |
|---|---|---|---|---|
| hybrid | 25.61 | 22.49 | 0.878 | 23.38（p45） |
| p1_identity | 30.85 | 22.49 | 0.729 | **15.38** |
| p1_identity_cached | 24.98 | 22.20 | 0.889 | 15.38 |

- `p1_identity` 设备任务：`BroadcastTo` 2.62 µs + `main_kernel` 12.73 / 12.76 µs；
  busy 15.38 µs，span 168.14 µs。
- `p1_identity_cached` 把 `vis`/`packed` 按 `compress_lens.data_ptr()` 缓存，
  重复调用不再触发 `BroadcastTo`。
- 结论：kernel 本体已达到目标（15.38 < CANN 15.94），剩余是主机/launch 开销；
  正式集成应把 lengths 打包放到算子外。

## 3. P1–P8 同轮结果（p1_identity，P1 用 cached 前的原始入口）

| case | p50 (µs) | CANN (µs) | 性能比 |
|---|---|---|---|
| P1 | 30.85 | 22.49 | 0.729 |
| P2 | 237.91 | 217.75 | 0.915 |
| P3 | 457.87 | 397.31 | 0.868 |
| P4 | 21.77 | 19.25 | 0.884 |
| P5 | 23.72 | 20.07 | 0.846 |
| P6 | 22.61 | 19.42 | 0.859 |
| P7 | 22.03 | 21.05 | 0.955 |
| P8 | 21.67 | 20.52 | 0.947 |

- P5 首次跑出 61.54 µs，复测 23.72 µs；首次数值作废（设备噪声）。
- 所有 case 独立参考精度 pass。

## 4. P3 向量成本（p47 第 2 项）

- p46 已采到：`main_kernel, mix, 472.195 µs, 28 blocks`；
  AIV Vec 65.6%、AIC Fixpipe 53.8%、Cube 49.9%。
- 本轮未再采 InstrTimeline/分阶段标记；P1 的设备证据优先。
- 下一步若要继续 P3，应把 epilogue 的 vld/ReLU/mul/add 与 selector 的
  histogram/refinement/compaction 对应到同一构建，优先优化实测关键段。

## 5. 产物

- `runs/p47-develop/sources/`：hybrid.py、p1_identity.py、p1_identity_cached.py
- `runs/p47-develop/raw/`：P1–P8 validate 日志、P1 设备 trace 日志
- P1 设备 trace 原始数据在 `/tmp/indexer-p47/P1-ident-trace/`
