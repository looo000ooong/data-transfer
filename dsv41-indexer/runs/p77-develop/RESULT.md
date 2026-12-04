# p77 RESULT

## 结论

- `p77_signed_fallback`（普通行沿用原选择器，仅含负权重或行最大值 ≤0 的行
  走 p76 精确排序键 selector）在 P3 上仍**回退**：两轮 p50 为
  470.84 / 469.09 µs，对照 `p70_p2_n256_stage3` 447.41 / 448.16 µs，
  **+5.2% / +4.7%**。
- **正确性全过**：P2/P3 有符号、全零、近并列、变长边界行均与精确 Torch 秩
  一致；P3 两轮独立参考 validate 亦 pass。即按行分流保留了 p76 的修复。
- 生成代码：P2/P3 ASC sha256 与 README 预验证一致
  （P2 `8c8fe50…ec1a`、P3 `9b98c3c…19f8`），可见 `vcmin` 权重检查、
  按行选择分支与精确 histogram。
- 同环 CANN P3 372.64 / 375.29 µs；base 比值 1.201 / 1.194，
  candidate 比值 1.264 / 1.250。
- 延迟未达“与原版持平或更低”的晋升门槛，未跑 `--full`。
- **候选不晋升，当前最优仍为 `p70_p2_n256_stage3`；**
  按行分流的有符号修复作为正确性方案保留。

## 当前最优算子

- 版本：`p70_p2_n256_stage3`
- 位置：`runs/p71-develop/sources/p70_p2_n256_stage3.py`
- 新构建（p74–p77 同构建）性能比：P3 约 0.889、P2 约 0.907（同环 paired-CANN）。

## 计时（µs，同轮 validate，p50，paired-CANN）

| round | base | candidate | delta | CANN | base/CANN | cand/CANN |
|---|---:|---:|---:|---:|---:|---:|
| P3-a | 447.41 | 470.84 | +5.2% | 372.64 | 1.201 | 1.264 |
| P3-b | 448.16 | 469.09 | +4.7% | 375.29 | 1.194 | 1.250 |

## 正确性（有符号用例）

- P3 signed：全负、正负混合、全零、近并列、变长（1024/1025/513/2048/511）通过。
- P2 signed：同型用例通过。
- 输出索引在 `[0, visible)`、严格递增、值与精确分数逐位一致、
  末尾 padding 为 `-1` / `-inf`。

## 证据

- `raw/build.log`：TileLang HEAD `f31c019d`、库 sha256、设备与 ASC sha256。
- `raw/P3-a.log`、`raw/P3-b.log`：两轮原始样本、p50/p90、精度、CANN。
- `raw/P2-signed.log`、`raw/P3-signed.log`：有符号/零/近并列/边界行结果。
- `raw/P2.asc`、`raw/P3.asc`、`raw/*-lower.log`：同构建 ASC 与 lowering 日志。
- `raw/sources.sha256`：两源码 sha256。
