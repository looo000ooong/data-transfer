# p63 轮次：选择器中间量写回与 refinement 除法

来源：`todo/p63/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4/5`（P2 mul 复测一轮 507035，CANN trace 首轮 507035，
已在设备 5 复测）。两个独立候选均从 p60 出发：
`p63_no_hi_store` 去掉初始 bin search 与 refinement 的 `hi_ub` 写回；
`p63_refine_mul_scale` 把每层 `127 / step` 改为 `127 * iv`。

## 1. 结论先行

1. **两个候选精度与语义全过**：P1–P8 独立精度通过；P2/P3 的 initial、
   in_place_update 全过；near-ties（n=2048/32768）三版全过。
2. **两个候选都回退**：
   - `p63_no_hi_store`：P3 440.29 → **456.46 µs（+3.67%，三轮）**，
     P2 230.51 → 237.88（+3.20%，三轮）。
   - `p63_refine_mul_scale`：P3 440.14 → **452.82 µs（+2.88%，三轮）**，
     P2 231.21 → 238.65（+3.22%，两轮）。
3. **设备主核同向变慢**：P3 单次 trace 主核 AIC/AIV 434.38/434.41 →
   451.39/451.42（no_hi，+3.9%）、447.06/447.09（mul，+2.9%）；
   AIC cycles 19.27M → 20.15M / 19.94M。
4. **ASC 确认改写生效**：no_hi 版不再生成上界 UB store（ASC 小 602B）；
   mul 版 `ivn = vmuls(iv, 127)`，对照为 `vdiv(127, step)`。
5. **P6–P8 无稳定收益**：mul 候选 P6 +1.0/+1.3/+0.2%、P7 +0.9/−0.2/+0.9%、
   P8 +0.8/+0.3/+0.5%（三轮），在噪声内偏慢。
6. **结论：两个候选都不晋升，保留 `p60_long_decode_fast`。**
   p60 对照本轮 P3 约 **0.899–0.901×**（CANN 394.8–396.8 / 439.6–441.3），
   基本贴在 0.9× 门槛上。

## 2. 精度与语义

| 变体 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P2/P3 edge | near-ties |
|---|---|---|---|---|---|---|---|---|---|---|
| p60_long_decode_fast | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p63_no_hi_store | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p63_refine_mul_scale | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |

- near-ties：seed 63，n=2048/32768，641 个近阈值/并列项，三版均 pass。

## 3. 计时（µs，同轮 validate，配对样本）

| case | p60 | p63_no_hi_store | 变化 | p60 | p63_refine_mul_scale | 变化 |
|---|---|---|---|---|---|---|
| P1 | 14.72 | 14.55 | −1.2% | 14.57 | 14.64 | +0.5% |
| P2 | 230.51 | 237.88 | **+3.20%** | 231.21 | 238.65 | **+3.22%** |
| P3 | 440.29 | 456.46 | **+3.67%** | 440.14 | 452.82 | **+2.88%** |
| P4 | 19.64 | 19.70 | +0.3% | 20.07 | 20.08 | +0.1% |
| P5 | 18.47 | 18.62 | +0.8% | 18.37 | 18.51 | +0.7% |
| P6 | — | — | — | 19.23 | 19.34 | +0.9% |
| P7 | — | — | — | 19.22 | 19.28 | +0.4% |
| P8 | — | — | — | 19.20 | 19.22 | +0.5% |

- P2/P3 为 3 轮均值（mul 的 P2 为 2 轮，另一轮 507035）；P4/P5 取复测正常轮。
- P6–P8 为 mul 候选 3 轮均值；P6 首轮对照 24.25 µs 偏高，复测回落到 19.23。
- 同轮 CANN：P3 394.8–396.8、P2 216.9–218.0 µs；p60 对照 P3 比值约 0.899–0.901。

## 4. P3 设备 trace（单次调用）

| 版本 | BroadcastTo (µs) | 主核 AIC (µs) | 主核 AIV (µs) | AIC cycles | AIV cycles |
|---|---|---|---|---|---|
| p60_long_decode_fast | 3.80 | 434.38 | 434.41 | 19,268,103 | 39,126,035 |
| p63_no_hi_store | 4.23 | 451.39 | 451.42 | 20,148,112 | 40,927,108 |
| p63_refine_mul_scale | 4.07 | 447.06 | 447.09 | 19,939,981 | 40,501,108 |
| CANN LightningIndexerV2 | — | 361.04 | 361.06 | 14,679,583 | 33,131,603 |

- 三个候选均为 3 条设备记录（BroadcastTo + 主核 AIC/AIV）；CANN 为 2 条。
- 去掉写回或把除法换成乘法都使主核变慢，说明收益不在这些指令本身，
  更可能是 UB 布局/调度变化带来的副作用。

## 5. 产物

- `runs/p63-develop/sources/`：p60_long_decode_fast.py、p63_no_hi_store.py、
  p63_refine_mul_scale.py
- `runs/p63-develop/raw/`：P1–P8 日志与复测、P2/P3 edge、near-ties、
  三份 P3 ASC、lowering 日志、四份 P3 trace 日志与解析结果
- `RESULT.md`、`summary.json`
