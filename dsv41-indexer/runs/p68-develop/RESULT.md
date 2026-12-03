# p68 RESULT

## 结论

- `p68_producer_first` P1–P8 精度全过；P2/P3 initial、in_place_update 全过。
- 仍回退：P3 435.38→478.05（+9.8%），复测 434.22→476.90、434.56→476.55；
  P2 230.58→252.04（+9.3%）。其余 shape ±0.8% 内。
- ASC 确认新 K 的 `asc_copy_gm2l1_nd2nz` 已位于旧 K 两次 GEMM 之间，
  但前面仍有 `asc_sync_pipe(PIPE_MTE2)` 和 MTE1 返槽等待。
- lowering 报 `M->MTE2` / `MTE2->M` 跨迭代 flag 环 malformed（p64 无）。
- **不晋升，保留 `p64_pair_wave_reverse`。**

## 当前最优算子

- 版本：`p64_pair_wave_reverse`
- 位置：`runs/p64-develop/sources/p64_pair_wave_reverse.py`
- P3 约 0.91×（CANN/ours）；P2 约 0.94×；P5–P8 约 1.03–1.15×。

## 计时（µs，同轮 validate，p50）

| case | p64 | p68 | 变化 |
|---|---|---|---|
| P1 | 14.52 | 14.55 | +0.2% |
| P2 | 230.58 | 252.04 | +9.3% |
| P3 | 435.38 | 478.05 | +9.8% |
| P4 | 19.99 | 20.07 | +0.4% |
| P5 | 18.88 | 19.04 | +0.8% |
| P6 | 19.27 | 19.29 | +0.1% |
| P7 | 19.16 | 19.11 | −0.2% |
| P8 | 19.37 | 19.38 | +0.1% |

P3 复测：434.22→476.90、434.56→476.55。同轮 CANN P3 396.88/396.17/396.09。

## 证据

- `raw/`：P1–P8 日志、P2/P3 edge、P3 两轮复测、两份 P3 ASC、lowering 日志
- `sources/`：p64_pair_wave_reverse.py、p68_producer_first.py
- ASC：p64 34813 B，p68 36635 B（+5.2%）
