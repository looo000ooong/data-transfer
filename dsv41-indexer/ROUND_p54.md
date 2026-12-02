# p54 轮次：融合核 score epilogue 调度

来源：`todo/p54/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4`。

## 1. 结论先行

1. **两个候选精度全过**：P1–P8 与 P2/P3 边界（含双链的并列/阈值筛选）均通过。
2. **`p54_epilogue_unroll4` 在 P2/P3 明显回退**：
   - P2 268.67 vs 231.15（**+16.2%**）；
   - P3 514.51 vs 440.46（**+16.8%**）；
   - P1/P4–P8 在噪声内。
3. **`p54_epilogue_two_chains` 中性**：
   - P2 231.30 vs 231.07（+0.10%）；
   - P3 442.06 vs 440.77（+0.29%）；
   - 其余在噪声内。
4. **P3 PipeTimeline（干净 p50 控制组）**：`main_kernel, mix, 441.38 µs,
   28 blocks, 56 mix`；平均 AIC cube 0.532、Fixpipe 0.561、MTE1 0.405、
   MTE2 0.474；AIV vec 0.682、scalar 0.103、MTE2 0.130、MTE3 0.075。
   AIC/AIV 平均活跃 426.2 / 429.9 µs，几乎完全重叠。
5. **`Source,PCSampling` 本轮为空**：msprof 报 “Profiling results are empty.
   No kernel profiling data was generated”，属采集/解析未产出，不是设备错误；
   P3 阶段归因仍用 PipeTimeline 与 p50 InstrTimeline。
6. **结论：保留 `p50_hist_register`。**

## 2. 精度

| 变体 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P2/P3 边界 |
|---|---|---|---|---|---|---|---|---|---|
| p50_hist_register | pass | pass | pass | pass | pass | pass | pass | pass | — |
| p54_epilogue_unroll4 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p54_epilogue_two_chains | pass | pass | pass | pass | pass | pass | pass | pass | pass |

- 双链改变浮点相加顺序，仍通过原容差与边界。

## 3. 计时（µs，同轮对照）

| case | p50_hist_register | unroll4 | two_chains | CANN |
|---|---|---|---|---|
| P1 | 14.46 | 14.67 | 14.60 | 17.03 / 21.99 |
| P2 | 231.15 | **268.67（+16.2%）** | 231.30（+0.10%） | 217.51 / 216.94 |
| P3 | 440.46 | **514.51（+16.8%）** | 442.06（+0.29%） | 396.34 / 395.40 |
| P4 | 21.55 | 21.59 | 21.13 | 22.56 / 19.30 |
| P5 | 23.88 | 24.05 | 23.58 | 19.26 / 18.14 |
| P6 | 22.18 | 22.22 | 21.60 | 20.28 / 19.80 |
| P7 | 21.86 | 21.90 | 21.88 | 19.37 / 20.42 |
| P8 | 21.78 | 21.89 | 22.06 | 19.99 / 19.56 |

- 控制组性能比（CANN/ours）：P1 1.18、P2 0.941、P3 0.900、P4 1.05、
  P5 0.807、P6 0.914、P7 0.886、P8 0.918。

## 4. ASC 证据（`f31c019d`）

- `p54_epilogue_unroll4-P3.asc`：两路 AIV 均为
  `for jg in 0..8` 外层 + `#pragma unroll` 的 4 头内层，累加次序不变。
- `p54_epilogue_two_chains-P3.asc`：`vector_f32 accum0[8]`、`accum1[8]`，
  `for j in 0..16` 同时更新两条链，输出前 `vadd(accum0, accum1)`；
  P2 同样生成。
- unroll4 的代码体积/指令调度导致 P2/P3 回退；双链缩短依赖但寄存器增加，
  净收益为零。

## 5. P3 PipeTimeline（p50 控制组）

| 核 | 平均活跃 (µs) | 主要 pipe 占比 |
|---|---|---|
| AIC | 426.2 | cube 0.532、fixpipe 0.561、mte1 0.405、mte2 0.474 |
| AIV | 429.9 | vec 0.682、scalar 0.103、mte2 0.130、mte3 0.075 |

- 指令事件占比（全核求和）：VECTOR 33.1%、MTE2 15.6%、CUBE 14.7%、
  FIXP 13.4%、SCALAR 10.6%、MTE1 9.8%、MTE3 2.7%。
- AIC/AIV 活跃时间几乎相同，跨组重叠已接近饱和。

## 6. 产物

- `runs/p54-develop/sources/`：p50_hist_register.py、unroll4、two_chains
- `runs/p54-develop/raw/`：P1–P8 日志、P2/P3 边界、三份 ASC、
  P3 PipeUtilization/OpBasicInfo、P3-pc.log（空结果）、progress.txt
