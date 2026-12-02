# p46 RESULT — 按设备任务拆分候选

工作机 162，TileLang f31c019d，ASCEND_RT_VISIBLE_DEVICES=4。
控制组 p43 `hybrid`。

## compact_lengths（P2/P3）

| case | hybrid | compact_lengths | 变化 | CANN |
|---|---|---|---|---|
| P2 | 237.28 µs | 236.13 µs | −0.49% | 216.97 µs |
| P3 | 457.69 µs | 455.08 µs | −0.57% | 388.96 µs |

两者独立参考精度均 pass。长度广播 64 → 8 个 int32（32 字节对齐）。

## P3 融合 kernel 流水（msprof）

`main_kernel, mix, 472.195 µs, Block Dim 28, Mix Block Dim 56`。

| 指标 | 均值 |
|---|---|
| aiv_vec_ratio | 0.656 |
| aic_fixpipe_ratio | 0.538 |
| aic_cube_ratio | 0.499 |
| aic_mte2_ratio | 0.505 |
| aiv_scalar_ratio | 0.102 |
| aiv_mte2_ratio | 0.121 |
| aiv_mte3_ratio | 0.075 |

AIV Vec 最忙（65.6%），确认临界路径是 AIV 向量工作量；top-k 未完全隐藏。

## P1 恒等输出

未落地。方案：p41 M-split 整行所有权 + lengths GM→UB + 恒等 VF + UB→GM，
物理宽度 256；需新写 P1 专用 kernel。

## P4–P8

沿用 p45 设备 busy（ours/CANN）：P4 5.70/9.77、P5 9.25/11.00、
P6 17.39/16.84、P7 17.35/16.27、P8 17.13/15.74。P4/P5 设备已优于 CANN。

## 产物

- `sources/`：hybrid.py、compact_lengths.py
- `raw/`：P2/P3 validate 日志、P3 msprof 日志
- `raw/P3-diag/`：PipeUtilization 等 8 个 CSV
