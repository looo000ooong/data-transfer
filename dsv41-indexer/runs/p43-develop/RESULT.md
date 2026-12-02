# p43 RESULT — 统一候选快速验证

工作机 162，TileLang f31c019d，ASCEND_RT_VISIBLE_DEVICES=3。
候选：`q_flat`（修复交付的 Q 搬运）与 `hybrid`（P2/P3 走 p41 m_split_ub，其余走 q_flat）。

## 精度

- P1–P3：q_flat dense 独立参考 max_abs = 6.1035e-5，pass；q_flat/hybrid topk pass。
- P4–P8：q_flat/hybrid topk 全部 pass。
- hybrid 的 P2/P3 走 m_split_ub，已删除 GM scratch，NaN scratch 检查不适用。

## 同轮计时（p50，µs）

| shape | q_flat | hybrid | CANN | 性能比 (CANN/hybrid) |
|---|---|---|---|---|
| P1 | 25.80 | 25.98 | 21.23 | 0.82 |
| P2 | 295.60 | 237.62 | 215.89 | 0.91 |
| P3 | 634.37 | 459.81 | 404.94 | 0.88 |
| P4 | 20.97 | 21.31 | 19.35 | 0.91 |
| P5 | 23.31 | 23.88 | 23.94 | 1.00 |
| P6 | 22.84 | 23.01 | 20.68 | 0.90 |
| P7 | 21.54 | 21.58 | 20.51 | 0.95 |
| P8 | 21.35 | 21.60 | 19.60 | 0.91 |

## 结论

1. hybrid 是当前单一口径的候选，P1–P8 全部通过独立精度检查。
2. P4/P5 的 3x 是 p41 变体集缺 decode 快路径造成的假象；修复后性能比为 0.91/1.00。
3. P2/P3 与 p41 一致（237.62/459.81），同轮 CANN 差 21.7/54.9 µs。
4. p42 的组件相减（topk 暴露 52%/43%）作废；不同布局不可相减。
5. 待办：msprof 设备区间并集与逐 kernel 映射尚未采集。

## 产物

- `sources/q_flat.py`、`sources/hybrid.py`
- `raw/P1-check.log` … `raw/P8-check.log`
