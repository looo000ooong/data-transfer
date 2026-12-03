# p75 RESULT

## 结论

- `p75_vmula`（每 head 广播权重，内层 `vmula` 取代 `vmuls`+`vadd`）在 P3 上
  **回退**：两轮 p50 为 484.29 / 481.84 µs，对照 `p70_p2_n256_stage3`
  447.51 / 448.07 µs，**+8.2% / +7.5%**。
- 精度：P3 两轮均 pass（独立参考，paired-CANN validate）。未跑 `--full`，
  因为 P3 无稳定收益，README 的门槛未满足。
- 生成代码：P3 ASC 76012→76116 B（+104 B），`simd_inst::vmula` 出现 4 次，
  对照 0 次；差异仅为 4 处 `vadd(vmuls(...))` → `vmula`，并在每个 `j`
  循环前多出一条 `vdup` 权重广播。ASC sha256
  `3770292…3a322d`（与 README WSL 预验证一致）。
- 同环 CANN P3 375.59 / 372.47 µs；base 比值 1.191 / 1.203，
  candidate 比值 1.289 / 1.294。
- **候选不晋升，当前最优仍为 `p70_p2_n256_stage3`。**
- 全负 score 探针（既有问题）复现失败：首行 1024 可见 key、全负分时
  选出了 ≥1024 的越界索引（首个坏结果见 `raw/P3-signed.log`），
  与 p75 的乘加改动无关，选择器未改。

## 当前最优算子

- 版本：`p70_p2_n256_stage3`
- 位置：`runs/p71-develop/sources/p70_p2_n256_stage3.py`
- 新构建（p74/p75 同构建）性能比：P3 约 0.889、P2 约 0.907（同环 paired-CANN）。

## 计时（µs，同轮 validate，p50，paired-CANN）

| round | base | candidate | delta | CANN | base/CANN | cand/CANN |
|---|---:|---:|---:|---:|---:|---:|
| P3-a | 447.51 | 484.29 | +8.2% | 375.59 | 1.191 | 1.289 |
| P3-b | 448.07 | 481.84 | +7.5% | 372.47 | 1.203 | 1.294 |

## 证据

- `raw/build.log`：TileLang HEAD `f31c019d`、加载库 sha256、设备信息。
- `raw/P3-a.log`、`raw/P3-b.log`：两轮原始样本、p50/p90、精度、CANN。
- `raw/p75_vmula-P3.asc`、`raw/p70_p2_n256_stage3-P3.asc`：同构建 ASC。
- `raw/*-lower-P3.log`：lowering 日志。
- `raw/sources.sha256`：两源码 sha256。
- `raw/P3-signed.log`：全负 score 探针失败日志与首个坏结果。
