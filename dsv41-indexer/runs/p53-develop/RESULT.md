# p53 RESULT

## 结论

- P6/P7/P8 × 2/4/8 分片的 flat 与 sharded 精度全过；P6 ties fixture 全过。
- 分片整体更慢：P6 32.87/33.84/58.41 vs flat 12.34；P7 42.62/37.75/47.67
  vs 12.37；P8 42.65/33.56/37.72 vs 12.32。
- 设备分段：P6 局部选择 7.03（flat 11.39），归并+add+cast+gather 合计 16.18；
  P8 15.79 vs 11.46。局部并行化的收益被归并与索引恢复抵消。
- **长 decode 保留现有平面选择器，不做分片归并。**
- 交付仍为 `p50_hist_register`。

## 当前最优算子

- 版本：`p50_hist_register`
- 位置：`runs/p50-develop/sources/p50_hist_register.py`
- 性能比（CANN/ours，p53 同轮）：P1 1.16、P2 0.943、P3 0.893、
  P4 0.713*、P5 0.849*、P6 0.934、P7 0.833、P8 0.923。
  `*` P4/P5 受设备争用。

## 证据

- `raw/`：P1–P8 控制、分片与 ties 日志、四份 trace_view.json
- `sources/`：sharded_topk.py、lower.py
