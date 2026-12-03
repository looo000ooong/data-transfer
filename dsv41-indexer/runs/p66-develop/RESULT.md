# p66 RESULT

## 结论

- 两候选 P1–P8 精度全过；P2/P3 initial、in_place_update 全过。
- 两候选都中性：
  - `p66_gemm_pair_early` P3 435.89→436.51（+0.14%），复测 +0.14%/+0.11%；
  - `p66_fixpipe_pair_early` P3 434.81→434.85（+0.01%），复测 −0.01%；
  - P2 均持平；其余差异在 ±1.5% 内且方向不稳定。
- ASC：p64 对照已是先两条 GEMM、再两条 Fixpipe；Fixpipe 提前版只移动了一条
  `asc_sync_wait`，GEMM 提前版交换两组角色与同步顺序，未产生新重叠。
- P3 trace：主核 428.76/428.79 → 429.68/429.70 µs（gemm，+0.21%）；
  AIC cycles 19.228M → 19.311M；CANN 361.17/361.20 µs。
- Fixpipe 提前版两次 trace 均 507035，未取得；按 ASC 判定为同一调度。
- **两候选都不晋升，保留 `p64_pair_wave_reverse`。**

## 当前最优算子

- 版本：`p64_pair_wave_reverse`
- 位置：`runs/p64-develop/sources/p64_pair_wave_reverse.py`
- P3 约 0.910×；其他 shape 与 p60 一致。

## 计时（µs，同轮 validate）

| case | p64 | gemm_early | p64 | fixpipe_early |
|---|---|---|---|---|
| P1 | 14.53 | 14.62 | 14.46 | 14.59 |
| P2 | 230.71 | 230.71 | 230.69 | 230.66 |
| P3 | 435.89 | 436.51 | 434.81 | 434.85 |
| P4 | 19.85 | 19.89 | 19.68 | 19.70 |
| P5 | 19.36 | 19.45 | 18.70 | 18.98 |
| P6 | 19.11 | 19.18 | 19.39 | 19.15 |
| P7 | 19.00 | 18.95 | 19.30 | 19.29 |
| P8 | 19.27 | 19.23 | 19.20 | 19.30 |

## 证据

- `raw/`：P1–P8 日志与复测、P2/P3 edge、三份 P3 ASC、lowering 日志、
  P3 trace 日志与解析结果
- `sources/`：p64_pair_wave_reverse.py、p66_gemm_pair_early.py、p66_fixpipe_pair_early.py
