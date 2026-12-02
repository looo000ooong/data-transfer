# p52 轮次：只清零候选压紧后的尾向量

来源：`todo/p52/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4/5`（P2 首轮 507035，设备 5 复测）。

## 1. 结论先行

1. **`p52_compact_tail` 精度全过**：P1–P8、`tail_check`（并列 + 64 边界两侧）、
   P2/P3 边界（相邻长度不同、原地修改）全部通过。
2. **性能中性，没有收益**（相对同轮 `p50_hist_register`）：
   - P2 231.88 vs 231.91（−0.01%）；
   - P3 441.62 vs 440.87（+0.17%）；
   - P1 +1.25%、P4 +0.96%、P5 −1.48%、P6 −1.10%、P7 +0.80%、P8 +0.47%，
     均在噪声内。
3. **ASC 确认尾清零生效**：
   - P3 两路 AIV 均有 `vcmp_ge(lanes, count)` 掩码，
     `vsts_norm(zf, cv_ub[(cnt>>6)*64], missing)` 只清尾向量；
   - P6 独立 top-k 同样生成尾条件；整块 `cap//64` 清零循环已删除。
4. **设备侧不变**：P6 busy 17.04 / span 117.65 µs（topk 10.85），
   P8 busy 16.93 / span 63.19 µs（topk 10.78），与 p50/p51 一致。
5. **结论：保留 `p50_hist_register` 为当前最优。**

## 2. 精度

| 变体 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | tail_check | P2/P3 边界 |
|---|---|---|---|---|---|---|---|---|---|---|
| p50_hist_register | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p52_compact_tail | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |

- P2 首轮与 P2 控制组边界首轮为设备 507035，设备 5 复测通过。

## 3. 计时（µs，同轮对照）

| case | p50_hist_register | p52_compact_tail | 变化 | CANN |
|---|---|---|---|---|
| P1 | 14.52 | 14.70 | +1.25% | 16.99 |
| P2 | 231.91 | 231.88 | −0.01% | 218.39 |
| P3 | 440.87 | 441.62 | +0.17% | 396.01 |
| P4 | 30.78 | 31.07 | +0.96% | 24.33 |
| P5 | 30.76 | 30.31 | −1.48% | 24.33 |
| P6 | 37.62 | 37.21 | −1.10% | 23.29 |
| P7 | 21.94 | 22.12 | +0.80% | 20.77 |
| P8 | 21.59 | 21.69 | +0.47% | 20.12 |

- P4/P5/P6 仍受设备争用影响，绝对值偏大；同轮两变体相对关系可用。

## 4. ASC 证据（`f31c019d`）

- `p52-P3.asc`：
  - `missing = vcmp_ge(lanes, count, v)`（行 160）；
  - `vsts_norm(zf, cv_ub[((cnt>>6)*64)], missing)`（行 162）；
  - 原 `for zc in cap//64` 的整块清零已不在。
- `p52-P6.asc`：`missing = vcmp_ge(lanes, count)`（行 104），
  掩码写回尾向量（行 106）。
- 与 WSL `b1950fcb` 的生成代码一致；收益被新增分支和屏障抵消。

## 5. 设备 trace（`p52_compact_tail`）

| case | busy (µs) | span (µs) | 融合核 (µs) | topk 单段 (µs) | topk 起点 (µs) |
|---|---|---|---|---|---|
| P6 | 17.04 | 117.65 | 6.18 / 6.16 | 10.85 | 106.80 |
| P8 | 16.93 | 63.19 | 6.14 / 6.12 | 10.78 | 52.41 |

- 与 p50/p51 的 P6 16.9–17.0、topk 10.6–10.8 相同。

## 6. 产物

- `runs/p52-develop/sources/`：p50_hist_register.py、p52_compact_tail.py
- `runs/p52-develop/raw/`：P1–P8 日志、P2 复测、tail_check、P2/P3 边界、
  `p52-P3.asc`、`p52-P6.asc`、progress.txt
