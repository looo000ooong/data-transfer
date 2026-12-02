# p58 RESULT

## 结论

- `p58_decode_fast` P1–P8 精度全过；P4/P5 输出所有权与 lengths 原地更新全过。
- 正式入口提速：P4 22.07 → 19.94 µs（−9.7%），P5 24.08 → 19.00 µs（−21.1%）；
  其余在噪声内。
- 设备调度不变：P4 两段约 6.2–7.1 µs、P5 约 10.4–10.9 µs；
  CANN `LightningIndexerV2` 9.28 / 11.51 µs。
- 仍有 host 余量：p58 19.68/17.72，bound 12.53/12.60，reused 7.28/9.97。
- **正式入口建议采用 shape 专用快速分派；交付基线仍以 p50 对照记录。**

## 当前最优算子

- 版本：`p58_decode_fast`（P4/P5 快速分派）；其余 shape 与 `p50_hist_register` 相同。
- 位置：`runs/p58-develop/sources/p58_decode_fast.py`
- 性能比（CANN/ours，p58 同轮 validate）：P1 1.175、P2 0.942、P3 0.897、
  P4 0.976、P5 0.742*、P6 0.860、P7 1.000、P8 0.892。
  `*` P5 CANN 分母本轮偏低（decode_submit 配对为 0.914）。

## 计时（µs，同轮 validate）

| case | p50_hist_register | p58_decode_fast |
|---|---|---|
| P4 | 22.07 | 19.94 |
| P5 | 24.08 | 19.00 |
| P2 | 231.48 | 231.08 |
| P3 | 440.25 | 441.07 |

## 证据

- `raw/`：P1–P8 日志、P2 复测、P4/P5 契约与三路径日志、八份 trace_view.json
- `sources/`：p50_hist_register.py、p58_decode_fast.py
