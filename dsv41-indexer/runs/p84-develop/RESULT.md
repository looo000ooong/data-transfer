# p84 RESULT

## 结论

- **p79（写死长度）并不更接近 CANN**：p79 400.95/400.49 µs，p80（实时
  长度）397.09/396.58 µs，p80 反而快约 1%。
- **两版都落后 CANN 约 9%**：CANN 362.65/364.17 µs，CANN/ours =
  0.913/0.918。
- **差距不在动态长度**：p80 的 live lengths 只带来约 4 µs 差异，方向还是
  更快；p79/p80 的差距可由 Fixpipe 253→230 µs 解释。
- **结构差异集中在 Fixpipe**：
  - Cube 两版几乎相同（193.6 vs CANN 195.5 µs）。
  - 我们的 Fixpipe 230–253 µs（占 task 58–63%），CANN 仅 120.7 µs
    （29.6%），约 2 倍。
  - 我们的 MTE1 41 µs、MTE2 202–211 µs、GM→L1 12.4 MB；
    CANN 为 137 µs、262 µs、26.1 MB。即我们用更少的搬运换来了更多
    L0C→UB/Fixpipe 时间。
- **计数口径提醒**：CANN 的 profiler task 为 417.4 µs，高于其计时
  363–364 µs；计数只用于定位结构差异，不能直接分解墙钟。
- **下一轮方向**：按 README，差异集中在 Fixpipe/score 交接，先做 score
  交接的单项候选（减少 L0C→UB 字节或改交接布局），保持 FP32 排名与值。
- 本轮仅诊断，不晋升；当前最优仍为 P5 `p83_decode`、P4 `p82_decode`、
  其余 `p80_live_qresident`。

## 计时（µs，p50，20 次/样本，16 轮）

| 变体 | 轮 a | 轮 b |
|---|---:|---:|
| `p79`（写死长度） | 400.95 | 400.49 |
| `p80`（实时长度） | 397.09 | 396.58 |
| CANN | 362.65 | 364.17 |

- p80 vs p79：−0.96% / −0.97%。
- p80 vs CANN：+9.49% / +8.91%。

## PMU（`main_kernel` / `LightningIndexerV2`，28 AIC / 56 AIV）

| 变体 | task µs | Cube (占比) | Fixpipe (占比) | MTE1 (占比) | MTE2 (占比) | GM→L1 |
|---|---:|---:|---:|---:|---:|---:|
| p79 | 404.44 | 193.63 (48.2%) | 253.09 (63.0%) | 41.12 (10.2%) | 211.45 (52.7%) | 12352 KB |
| p80 | 402.78 | 193.63 (48.5%) | 230.23 (57.7%) | 41.59 (10.4%) | 202.26 (50.7%) | 12357 KB |
| CANN | 417.42 | 195.49 (47.9%) | 120.72 (29.6%) | 137.09 (33.6%) | 262.30 (64.2%) | 26081 KB |

- Cube 基本持平，说明 GEMM 不是差距来源。
- 我们的 Fixpipe 约为 CANN 的 2 倍，是最大的结构性差异。
- 我们的 MTE1/MTE2/GM→L1 都低于 CANN，说明不是搬运不足。
- CANN 的 profiler task 高于其计时值，计数仅作线索。

## 生成代码

- p79 ASC SHA256：`052dc32b…d39b69e3`（与历史一致）。
- p80 ASC SHA256：`9a6dc48e…d74bdb`（与历史一致）。
- 两版均为 M256×N128×K128、Q 在 K 循环外驻留、FP32 Fixpipe、精确 FP32
  选择；p80 额外读取实时长度。

## 当前最优

- P5：`p83_decode.py`
- P4：`p82_decode.py`
- 其余：`p80_live_qresident`

## 证据

- `raw/environment.log`、`raw/run.log`
- `raw/P3-p79.asc`、`raw/P3-p80.asc`、`raw/asc.sha256`、`raw/P3-lower.log`
- `raw/P3-a.log`、`raw/P3-b.log`
- `raw/pmu-p79/`、`raw/pmu-p80/`、`raw/pmu-cann/` 的
  `OpBasicInfo.csv`、`PipeUtilization.csv`、`Memory.csv`
- `raw/pmu-*.log`、`raw/msprof-op-help.txt`
