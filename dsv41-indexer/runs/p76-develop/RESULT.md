# p76 RESULT

## 结论

- `p76_exact_radix`（FP32 分数编码为单调 `uint32` 键，六轮整数 histogram 找第
  512 名）在 P3 上**回退**：两轮 p50 为 490.78 / 488.28 µs，对照
  `p70_p2_n256_stage3` 447.20 / 448.72 µs，**+9.7% / +8.8%**。
- **正确性全过**：P2/P3 的有符号、全零、近并列、变长边界行均与精确 Torch
  秩一致（`check_signed.py`），P3 两轮独立参考 validate 亦 pass。
  即整数排序键方案修复了 p75 确认的全负分数越界问题。
- 生成代码：P2/P3 ASC sha256 与 README 预验证完全一致
  （P2 `53b8622…d65e1b3`、P3 `0fb445f…ebfe38e`），可见六轮整数键 histogram。
- 同环 CANN P3 372.29 / 372.52 µs；base 比值 1.201 / 1.205，
  candidate 比值 1.318 / 1.311。
- 精度通过但无收益，未跑 `--full`（README 门槛为“稳定收益且精度通过”）。
- **候选不晋升，当前最优仍为 `p70_p2_n256_stage3`；**
  有符号正确性方案保留为后续比较依据。

## 当前最优算子

- 版本：`p70_p2_n256_stage3`
- 位置：`runs/p71-develop/sources/p70_p2_n256_stage3.py`
- 新构建（p74/p75/p76 同构建）性能比：P3 约 0.889、P2 约 0.907（同环 paired-CANN）。

## 计时（µs，同轮 validate，p50，paired-CANN）

| round | base | candidate | delta | CANN | base/CANN | cand/CANN |
|---|---:|---:|---:|---:|---:|---:|
| P3-a | 447.20 | 490.78 | +9.7% | 372.29 | 1.201 | 1.318 |
| P3-b | 448.72 | 488.28 | +8.8% | 372.52 | 1.205 | 1.311 |

## 正确性（有符号用例）

- P3 signed：全负、正负混合、全零、近并列、变长（1024/1025/513/2048/511）通过。
- P2 signed：同型用例通过。
- 输出索引均在 `[0, visible)`、严格递增、值与精确分数逐位一致、
  末尾 padding 为 `-1` / `-inf`。

## 证据

- `raw/build.log`：TileLang HEAD `f31c019d`、库 sha256、设备与 ASC sha256。
- `raw/P3-a.log`、`raw/P3-b.log`：两轮原始样本、p50/p90、精度、CANN。
- `raw/P2-signed.log`、`raw/P3-signed.log`：有符号/零/近并列/边界行结果。
- `raw/P2.asc`、`raw/P3.asc`、`raw/*-lower.log`：同构建 ASC 与 lowering 日志。
- `raw/sources.sha256`：两源码 sha256。
