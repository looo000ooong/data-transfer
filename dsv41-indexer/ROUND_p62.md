# p62 轮次：32B 对齐的 prefill lengths 紧凑打包

来源：`todo/p62/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4/5`（P2 候选 edge、CANN trace 首轮遇 507035，
已在设备 5 复测）。对照 `p60_long_decode_fast`，候选 `p62_compact_lengths`：
把每行 lengths 打包从 64 个 int32 改为 8 个，仍保留每行独立 32B 对齐段、
host 打包、原始 `cl`、同一 AIV 行映射、选择器与 score。

## 1. 结论先行

1. **`p62_compact_lengths` 精度与语义全过**：P1–P8 独立精度通过；
   P2/P3 的 initial、in_place_update 全过（P2 候选 edge 首轮 507035，设备 5 复测 pass）。
2. **没有收益，反而更慢**：P3 440.06 → **446.29 µs（+1.43%，三轮均值）**；
   P2 231.07 → 232.38（+0.57%，三轮均值）；其余在噪声内。
3. **BroadcastTo 确实变小**：P3 单次 trace 中 3.84 → 3.64 µs（−0.20 µs）；
   但主混合核 433.09 → 438.20 µs（**+5.11 µs**），AIC cycles 19.24M → 19.43M
   （+0.97%）、AIV cycles 38.82M → 39.20M（+0.97%）。
4. **ASC 确认打包生效**：每行 `cl_pack` 搬运 256B → 32B，行步长 64 → 8 个 int32；
   但更小的搬运没有缩短主核，反而使主核变慢。
5. **结论：不晋升 p62，保留 `p60_long_decode_fast` 为当前最优。**
   P3 仍约 0.888×，未达到 0.9×。

## 2. 精度与语义

| 变体 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P2/P3 edge |
|---|---|---|---|---|---|---|---|---|---|
| p60_long_decode_fast | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p62_compact_lengths | pass | pass | pass | pass | pass | pass | pass | pass | pass |

- edge 检查项：initial、in_place_update（lengths 原地更新后结果正确）。

## 3. 计时（µs，同轮 validate，P2/P3 为三轮）

| case | p60_long_decode_fast | p62_compact_lengths | 变化 | CANN | 候选比值 |
|---|---|---|---|---|---|
| P1 | 14.64 | 14.66 | +0.13% | 22.62* | 1.543* |
| P2 | 231.07 | 232.38 | +0.57% | 216.73 | 0.933 |
| P3 | 440.06 | **446.29** | **+1.43%** | 396.11 | **0.888** |
| P4 | 19.71 | 19.77 | +0.27% | 19.67 | 0.995 |
| P5 | 18.97 | 19.02 | +0.27% | 19.04 | 1.001 |
| P6 | 19.26 | 19.28 | +0.15% | 19.52 | 1.012 |
| P7 | 19.14 | 19.25 | +0.59% | 20.06 | 1.042 |
| P8 | 19.33 | 19.32 | −0.04% | 19.82 | 1.026 |

- P3 三轮：对照 439.83 / 440.06 / 440.28，候选 446.22 / 446.17 / 446.49。
- P2 三轮：对照 230.68 / 231.65 / 230.88，候选 232.57 / 232.40 / 232.17。
- \* P1 本轮 CANN 分母 22.62 µs 明显高于 p61 同轮 19.68 µs，P1 比值不作跨轮比较。

## 4. P3 设备 trace（单次调用）

| 版本 | BroadcastTo (µs) | 主核 AIC (µs) | 主核 AIV (µs) | AIC cycles | AIV cycles |
|---|---|---|---|---|---|
| p60_long_decode_fast | 3.84 | 433.06 | 433.09 | 19,243,536 | 39,081,537 |
| p62_compact_lengths | 3.64 | 438.18 | 438.20 | 19,429,945 | 39,425,527 |
| CANN LightningIndexerV2 | — | 360.65 | 360.67 | 14,671,194 | 33,078,266 |

- 两份候选 trace 均为 3 条设备记录（BroadcastTo + 主核 AIC/AIV）；CANN 为 2 条。
- 紧凑打包省下约 0.2 µs 的 BroadcastTo，但主核多出约 5.1 µs，净回退。

## 5. 产物

- `runs/p62-develop/sources/`：p60_long_decode_fast.py、p62_compact_lengths.py
- `runs/p62-develop/raw/`：P1–P8 日志、P2/P3 三轮日志、P2/P3 edge 日志、
  两份 P3 ASC、两份 lowering 日志、三份 P3 trace 日志与解析结果
- `RESULT.md`、`summary.json`
