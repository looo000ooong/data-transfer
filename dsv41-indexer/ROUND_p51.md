# p51 轮次：在 SIMD VF 内完成直方图 refinement

来源：`todo/p51/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4/5`（首轮多次 507035，复测换设备）。

## 1. 结论先行

1. **两个候选精度都通过**：`p51_refine_fused`、`p51_refine_operands`
   P1–P8 全过，P2/P3 边界（相邻长度不同、原地修改）全过。
2. **两个候选都没有带来收益，反而略慢**：
   - P2：fused 241.51 vs 231.62（**+4.27%**）、operands 231.72 vs 230.89（+0.36%）；
   - P3：fused 462.37 vs 441.50（**+4.72%**）、operands 444.39 vs 440.27（+0.94%）。
3. **P1、P7、P8 在噪声内**（P1 14.58–14.63 vs 14.50–14.69）。
4. **设备侧融合核时间基本不变**：P4 busy 5.28 / span 78.64 µs，
   P6 busy 16.93 / span 84.05 µs，topk 单段 10.81 µs；与 p50 一致。
5. **ASC 确认改动生效**：refinement 的 `chistv2` 与 `cum` 的 `vcmps_le`
   同处一个 VF；operands 的扫描循环直接使用 `iv` 向量、复用 `lovb`。
   因此变慢不是「没融合」，而是融合后的调度/寄存器压力。
6. **结论：保留 `p50_hist_register` 为当前最优。**

## 2. 精度

| 变体 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P2/P3 边界 |
|---|---|---|---|---|---|---|---|---|---|
| p50_hist_register | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p51_refine_fused | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p51_refine_operands | pass | pass | pass | pass | pass | pass | pass | pass | pass |

- P2/P3 首轮为设备 507035；P2 在设备 5 复测通过，
  P3 operands 在设备 4 复测通过，P3 fused 在设备 5 复测通过。

## 3. 计时（µs，同轮对照）

| case | p50_hist_register | p51_refine_fused | p51_refine_operands | CANN |
|---|---|---|---|---|
| P1 | 14.69 / 14.50 | 14.63 | 14.58 | 22.62 / 21.92 |
| P2 | 231.62 / 230.89 | 241.51（+4.27%） | 231.72（+0.36%） | 217.33 / 218.30 |
| P3 | 441.50 / 440.27 | 462.37（+4.72%） | 444.39（+0.94%） | 394.86 / 395.59 |
| P4 | 62.49 / 21.79* | 62.90* | 21.98 | 22.74 / 17.18 |
| P5 | 60.10 / 34.33* | 59.37* | 34.14* | 20.24 / 18.16 |
| P6 | 60.59 / 25.69* | 60.08* | 25.52* | 25.67 / 19.64 |
| P7 | 21.69 / 21.98 | 21.75 | 21.84 | 20.25 / 20.96 |
| P8 | 21.62 / 21.82 | 21.47 | 21.88 | 19.98 / 19.14 |

- `*` 为设备争用下的墙钟，P4/P5/P6 的绝对值不可用；同轮两变体相对关系仍成立。
- P2/P3 的百分比是相对同一次运行里的 `p50_hist_register`。

## 4. ASC 证据（`f31c019d`）

- `p51_refine_operands-P3.asc`：
  - refinement 扫描 `vmul(vsub(x, lovb), iv)`（行 170），不再读 UB 缩放；
  - `chistv2`（行 174）后紧接 `vcmps_le(cum, cp-512)`（行 176），同一 VF；
  - `lon = vadd(lovb, vmul(bv, step))`（行 180）。
- `p51_refine_operands-P6.asc`：同样 `chistv2`（行 118）+ `vcmps_le`（行 120）同 VF，
  扫描使用 `iv`（行 114）。
- 说明 WSL `b1950fcb` 的生成代码结论在 `f31c019d` 上成立；性能回退来自调度，
  不是融合未生效。

## 5. 设备 trace（`p51_refine_operands`）

| case | busy (µs) | span (µs) | 融合核 (µs) | topk 单段 (µs) | topk 起点 (µs) |
|---|---|---|---|---|---|
| P4 | 5.28 | 78.64 | 2.68 / 2.65 | 2.60 | 76.03 |
| P6 | 16.93 | 84.05 | 6.11 / 6.09 | 10.81 | 73.24 |

- 与 p50 的 P4 5.0/75.0、P6 16.9/127.8 相比，融合核本体不变；
  墙钟差异来自 launch 间隔。

## 6. 产物

- `runs/p51-develop/sources/`：p50_hist_register.py、p51_refine_fused.py、
  p51_refine_operands.py
- `runs/p51-develop/raw/`：P1–P8 日志、P2/P3 复测与边界、
  `p51_refine_operands-P3.asc`、`p51_refine_operands-P6.asc`、progress.txt
