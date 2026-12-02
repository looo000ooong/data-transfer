# p49 RESULT

## 结论

- `p48_control`（= p48 `p1_live_lengths`）P1–P8 独立精度全过，仍是当前最优版本。
- `p49_live_lengths` / `p49_mask_guard` 在 P2/P3 失败：`invalid index` 奇数行
  （P2 row=1063、P3 row=563；mask_guard P2 row=1066）。P1、P4–P8 通过。
- 根因：融合选择器的行所有权不是 P1 的「每 AIV 一行」，`dual_copy(cl[row:row+qg])`
  的 2:1 切分把相邻两行分给两路 AIV，与选择器实际使用的行基址不匹配。
- P3 InstrTimeline 本轮未采（设备 507035）。

## 当前最优算子

- 版本：p48 `p1_live_lengths`（p49 中的 `p48_control`）
- 位置：`runs/p48-develop/sources/p1_live_lengths.py`
  （本轮镜像：`runs/p49-develop/sources/p48_control.py`）
- 性能比（CANN/ours）：P1 1.59、P2 0.912、P3 0.860、P4 0.906、
  P5 0.815、P6 0.920、P7 0.909、P8 0.976。

## 计时

P1 三变体 p50：14.43 / 14.49 / 14.51 µs，CANN 20.11 µs（1.39–1.40）。

| case | p48_control | p49_live_lengths | p49_mask_guard | CANN |
|---|---|---|---|---|
| P4 | 21.33 | 21.31 | 21.29 | 23.28 |
| P5 | 23.50 | 23.49 | 23.59 | 24.01 |
| P6 | 22.10 | 22.11 | 22.11 | 20.17 |
| P7 | 21.90 | 21.81 | 21.72 | 21.95 |
| P8 | 22.05 | 21.91 | 22.05 | 18.90 |

## 证据

- `raw/P1.log`、`raw/P2.log`、`raw/P3.log`、`raw/P2mg.log`、`raw/P2fix.log`、
  `raw/P4.log`–`raw/P8.log`
- `sources/`：p48_control.py、p49_live_lengths.py、p49_mask_guard.py、
  p49_instr.py、p49_live_fix.py
