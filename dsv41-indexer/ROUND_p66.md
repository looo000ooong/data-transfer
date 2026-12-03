# p66 轮次：融合 score 的 GEMM 与 Fixpipe 发射次序

来源：`todo/p66/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4/5`（若干 P3/P2 复测与 Fixpipe trace 遇 507035）。
对照 p64，两个候选均只改融合 score 内两条独立 GEMM 与两条 Fixpipe 的先后：
`p66_gemm_pair_early` 先发两条 GEMM 再交接；`p66_fixpipe_pair_early`
先发两条 GEMM、再发两条 L0C→UB 搬运，最后两段 epilogue。

## 1. 结论先行

1. **两个候选精度与语义全过**：P1–P8 独立精度通过；P2/P3 的 initial、
   in_place_update 全过。
2. **两个候选都没有收益**：
   - `p66_gemm_pair_early`：P3 435.89 → 436.51（+0.14%），复测
     434.44 → 435.05（+0.14%）、434.96 → 435.44（+0.11%）；P2 持平。
   - `p66_fixpipe_pair_early`：P3 434.81 → 434.85（+0.01%），复测
     434.78 → 434.75（−0.01%）；P2 持平。
3. **ASC 显示三者本来就近似同一调度**：p64 对照已经是
   `gemm(acc1) → gemm(acc0) → fixpipe(acc1) → fixpipe(acc0)`；
   Fixpipe 提前版与对照只差一条 `asc_sync_wait(PIPE_FIX, PIPE_M, 0)` 的位置；
   GEMM 提前版交换了两组的 L0C/UB 角色与同步顺序，没有产生新的重叠。
4. **设备主核同向持平**：P3 单次 trace 主核 AIC/AIV
   p64 428.76/428.79 → gemm 429.68/429.70 µs（+0.21%），AIC cycles
   19.228M → 19.311M；CANN 361.17/361.20 µs。
5. **结论：两个候选都不晋升，保留 `p64_pair_wave_reverse`。**
   P3 仍约 0.910×。

## 2. 精度与语义

| 变体 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P2/P3 edge |
|---|---|---|---|---|---|---|---|---|---|
| p64_pair_wave_reverse | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p66_gemm_pair_early | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p66_fixpipe_pair_early | pass | pass | pass | pass | pass | pass | pass | pass | pass |

## 3. 计时（µs，同轮 validate，各候选与自己的配对对照）

| case | p64 | gemm_early | 变化 | p64 | fixpipe_early | 变化 |
|---|---|---|---|---|---|---|
| P1 | 14.53 | 14.62 | +0.6% | 14.46 | 14.59 | +0.9% |
| P2 | 230.71 | 230.71 | 0.0% | 230.69 | 230.66 | −0.02% |
| P3 | 435.89 | 436.51 | +0.14% | 434.81 | 434.85 | +0.01% |
| P4 | 19.85 | 19.89 | +0.2% | 19.68 | 19.70 | +0.1% |
| P5 | 19.36 | 19.45 | +0.4% | 18.70 | 18.98 | +1.5% |
| P6 | 19.11 | 19.18 | +0.4% | 19.39 | 19.15 | −1.2% |
| P7 | 19.00 | 18.95 | −0.3% | 19.30 | 19.29 | −0.05% |
| P8 | 19.27 | 19.23 | −0.2% | 19.20 | 19.30 | +0.5% |

- P3 复测（同设备交错）：gemm 434.44→435.05、434.96→435.44；
  fixpipe 434.78→434.75。
- P2 复测：gemm 231.28→231.50；fixpipe 231.08→230.63、230.09→230.50。
- 所有差异在 ±1.5% 内，且复测方向不稳定，判定为中性。
- 同轮 CANN：P3 395.6–396.6、P2 217.2–218.3 µs；候选 P3 比值约 0.910。

## 4. P3 设备 trace（单次调用）

| 版本 | BroadcastTo (µs) | 主核 AIC (µs) | 主核 AIV (µs) | AIC cycles | AIV cycles |
|---|---|---|---|---|---|
| p64_pair_wave_reverse | 4.02 | 428.76 | 428.79 | 19,227,549 | 39,042,005 |
| p66_gemm_pair_early | 4.16 | 429.68 | 429.70 | 19,311,274 | 39,224,318 |
| p66_fixpipe_pair_early | — | — | — | — | — |
| CANN LightningIndexerV2 | — | 361.17 | 361.20 | 14,677,533 | 33,145,693 |

- Fixpipe 提前版两次 trace 均遇 507035，未取得；其 ASC 与对照只差一条
  `asc_sync_wait` 的位置，主核按 ASC 判定为同一调度。覆盖缺口如实保留。

## 5. 产物

- `runs/p66-develop/sources/`：p64_pair_wave_reverse.py、p66_gemm_pair_early.py、
  p66_fixpipe_pair_early.py
- `runs/p66-develop/raw/`：P1–P8 日志与复测、P2/P3 edge、三份 P3 ASC、
  lowering 日志、P3 trace 日志与解析结果
- `RESULT.md`、`summary.json`
