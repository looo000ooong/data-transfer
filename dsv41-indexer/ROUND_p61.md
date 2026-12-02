# p61 轮次：融合 score 的组长度守卫提升

来源：`todo/p61/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4/5`（P3 前两轮、P2 edge 首轮遇 507035，已换设备复测）。
对照 `p60_long_decode_fast`，候选 `p61_group_max`；`build.py` 将四条 lengths
读取与求最大值移到每组 K 迭代之前，循环内只比较 `kt*512 < group_max`。

## 1. 结论先行

1. **`p61_group_max` 精度与语义全过**：P1–P8 独立精度通过；P2/P3 的
   initial 与 in_place_update 全过。
2. **没有收益**：P3 439.85 → **442.02 µs（+0.49%）**，P2 230.65 → 231.19
   （+0.23%）；其余差异在噪声内。
3. **设备段同向略增**：P3 单次 trace 中主混合核 AIC/AIV 435.32 → 437.33 µs，
   AIC cycles 19.29M → 19.39M（+0.49%），AIV cycles 38.91M → 39.10M（+0.49%）。
   守卫提升没有减少 AIC/AIV 的活跃区间或等待。
4. **ASC 确认改写生效**：候选在 K tile 循环前计算 `group_max`，循环内仅
   `bool __cond_0 = ((kt * 512) < group_max)`；对照在循环内比较四个 `cl[...]`。
5. **结论：不晋升 p61，保留 `p60_long_decode_fast` 为当前最优。**
   P3 仍约 0.894×，本轮未缩小与 CANN 的差距。

## 2. 精度与语义

| 变体 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P2/P3 edge |
|---|---|---|---|---|---|---|---|---|---|
| p60_long_decode_fast | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p61_group_max | pass | pass | pass | pass | pass | pass | pass | pass | pass |

- edge 检查项：initial、in_place_update（lengths 原地更新后结果正确）。

## 3. 计时（µs，同轮 validate）

| case | p60_long_decode_fast | p61_group_max | 变化 | CANN | 候选比值 |
|---|---|---|---|---|---|
| P1 | 14.68 | 14.66 | −0.14% | 19.68 | 1.342 |
| P2 | 230.65 | 231.19 | +0.23% | 217.73 | 0.942 |
| P3 | 439.85 | **442.02** | **+0.49%** | 394.97 | **0.894** |
| P4 | 20.10 | 20.08 | −0.10% | 19.10 | 0.951 |
| P5 | 19.18 | 19.30 | +0.58% | 19.82 | 1.027 |
| P6 | 19.16 | 19.41 | +1.31% | 20.20 | 1.041 |
| P7 | 20.57 | 20.15 | −2.08% | 25.53 | 1.267 |
| P8 | 19.31 | 19.38 | +0.35% | 18.92 | 0.976 |

- P7 的 −2.08% 落在样本噪声内（对照样本 20.06–21.84 µs），不作为收益证据。

## 4. P3 设备 trace（单次调用）

| 版本 | 主核 AIC (µs) | 主核 AIV (µs) | AIC cycles | AIV cycles | BroadcastTo (µs) |
|---|---|---|---|---|---|
| p60_long_decode_fast | 435.32 | 435.30 | 19,290,867 | 38,910,867 | 3.95 |
| p61_group_max | 437.33 | 437.31 | 19,385,338 | 39,101,468 | 4.16 |

- 两份 trace 均为 3 条设备记录（BroadcastTo + 主核 AIC/AIV）。
- 主核时长与 cycles 同向增加约 0.5%，与墙钟 +0.49% 一致；无等待缩短。

## 5. 产物

- `runs/p61-develop/sources/`：p60_long_decode_fast.py、p61_group_max.py
- `runs/p61-develop/raw/`：P1–P8 日志、P3 复测、P2/P3 edge 日志、
  两份 P3 ASC、两份 lowering 日志、两份 P3 trace 日志
- `RESULT.md`、`summary.json`
