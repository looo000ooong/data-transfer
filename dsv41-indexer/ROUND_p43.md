# p43 轮次：统一候选与实卡性能复盘

来源：`todo/p43/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=3`。本轮先做最小验证：生成 `q_flat` / `hybrid`，
用独立参考跑 P1–P8，并记录同轮 CANN 基线。

## 1. 结论先行

1. **`hybrid` 通过 P1–P8 独立精度检查**。P1–P3 的 dense 独立参考
   `max_abs = 6.10e-5`；P4–P8 topk 全部 pass。
2. **P4/P5 的 3x 是假象，已排除**。p41 变体集没有 p37 交付的 decode 快路径，
   所以 P4/P5 是 3.18x/2.93x；修复后的 `hybrid` 走同一交付路径，
   P4/P5 性能比是 **0.91 / 1.00**。p42 里「P4/P5 固定开销 3x」的归因作废。
3. **统一口径的 8 个比值**（性能比 = CANN 时间 / hybrid 时间，越大越好；
   1.00 表示与 CANN 持平）：

   | shape | hybrid p50 (µs) | CANN (µs) | 性能比 |
   |---|---|---|---|
   | P1 | 25.98 | 21.23 | 0.82 |
   | P2 | 237.62 | 215.89 | 0.91 |
   | P3 | 459.81 | 404.94 | 0.88 |
   | P4 | 21.31 | 19.35 | 0.91 |
   | P5 | 23.88 | 23.94 | 1.00 |
   | P6 | 23.01 | 20.68 | 0.90 |
   | P7 | 21.58 | 20.51 | 0.95 |
   | P8 | 21.60 | 19.60 | 0.91 |

4. **P2/P3 与 p41 一致**：237.62 / 459.81 µs，差异在噪声内；同轮 CANN 为
   215.89 / 404.94 µs，差距 21.7 / 54.9 µs。
5. **p42 的「组件相减得到 topk 暴露时间」不再作为决策依据**：p36 组件与
   p41 融合的布局、工作分配、版本不同，相减不成立（README 已明确指出）。

## 2. 候选构建

`todo/p43/build.py`：

- `q_flat`：`todo/p41/build.py` 的 `q_flat` 作用于当前交付
  `delivery/indexer_fwd_v41.py`，只修大 score 的 Q 搬运。
- `hybrid`：`q_flat` + p41 `m_split_ub` 的尾部；分派条件改为
  `tuple(q.shape[:2]) in ((1, 4096), (4, 2048))`（P2/P3），其余六例走修复后的交付路径。

源码见 `runs/p43-develop/sources/{q_flat,hybrid}.py`。

## 3. 精度（独立参考）

命令：

```bash
python ../p40/validate.py "$OUT/sources" "P$i" q_flat hybrid
```

- P1/P2/P3：`q_flat` dense 独立参考 `dense_max_abs = 6.1035e-5`，pass；
  `q_flat` 与 `hybrid` 的 topk 均 pass。
- P4–P8：`q_flat` 与 `hybrid` topk 均 pass。
- `hybrid` 的 P2/P3 走 `m_split_ub`，该版本已删除 GM scratch `o` 的读写，
  因此 NaN scratch 检查对它不适用；正确性由独立参考覆盖。

## 4. 同轮三方基线（Python 摊销，兼容列）

| shape | q_flat | hybrid | CANN |
|---|---|---|---|
| P1 | 25.80 | 25.98 | 21.23 |
| P2 | 295.60 | 237.62 | 215.89 |
| P3 | 634.37 | 459.81 | 404.94 |
| P4 | 20.97 | 21.31 | 19.35 |
| P5 | 23.31 | 23.88 | 23.94 |
| P6 | 22.84 | 23.01 | 20.68 |
| P7 | 21.54 | 21.58 | 20.51 |
| P8 | 21.35 | 21.60 | 19.60 |

- `hybrid` 相对 `q_flat`：P2 −19.6%、P3 −27.5%；其余 shape 差异 ≤1.7%（噪声）。
- P4/P5 的 `hybrid` 略慢于 `q_flat`（+1.6% / +2.5%），但性能比都在 0.91 以上，
  与 p41 的 3x 完全不是一回事。

## 5. 与 p42 的口径修正

- p42 §4 用 p36 组件时间相减得到「P2 topk 暴露 52%、P3 43%」，本轮按 README
  的要求作废：组件与融合不是同一布局/工作分配，不能相减。
- p42 的「P4/P5 3x」来自 p41 变体集缺 decode 快路径；本轮 `hybrid` 已回到
  0.91 / 1.00，说明该差距不是 launch 或固定开销，而是候选构建差异。

## 6. 尚未完成（需要设备时间）

本轮只做了 Python 摊销的快速验证；README 要求的 msprof 设备区间并集、
逐 kernel 映射、PipeTimeline 诊断尚未采集。下一步：

1. 用 `profile_case.py` + `msprof op` 采 P2/P3 融合与 P4/P5 两个 standalone
   kernel 的设备时间，确认 Python 摊销列与设备时间的偏差。
2. P4/P5 若设备时间性能比仍接近 1.00，则无需做 decode 专用融合；若设备时间明显
   高于 Python 列，再查 launch 间隙与辅助 kernel。
3. P1 若第二次 launch/物理补齐占主导，再做 `C<=K` 单 kernel。

## 7. 产物

- `runs/p43-develop/sources/`：q_flat.py、hybrid.py
- `runs/p43-develop/raw/`：P1–P8 的 validate 日志（含独立参考与 p50）
- `runs/p43-develop/RESULT.md`、`summary.json`
