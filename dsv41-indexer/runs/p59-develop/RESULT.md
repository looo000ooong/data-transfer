# p59 RESULT

## 结论

- `p59_prepared` P1–P8 精度全过；P4/P5 输出所有权与 lengths 原地更新全过。
- 显式绑定收益（同脚本配对）：
  - P4 public 16.37 → prepared **13.99 µs**，CANN 16.20，比值 1.158；
  - P5 public 17.77 → prepared **14.22 µs**，CANN 16.37，比值 1.151。
- 公开入口仍为 p58；validate 中 p59 与 p58 一致（噪声内）。
- 设备调度不变（score + 独立 top-k），只把视图/JIT 绑定移出调用。
- 适用条件：输入存储稳定、连续 bf16/fp32/int32、默认 mask/offset=0。

## 当前最优算子

- 版本：`p59_prepared`（调用方显式复用输入存储时）/ `p58_decode_fast`（默认公开入口）
- 位置：`runs/p59-develop/sources/p59_prepared.py`、
  `runs/p58-develop/sources/p58_decode_fast.py`
- 配对比值：P4 1.158、P5 1.151（prepared vs CANN）。

## 计时（µs，`measure_prepared.py`）

| case | public | prepared | CANN |
|---|---|---|---|
| P4 | 16.37 | 13.99 | 16.20 |
| P5 | 17.77 | 14.22 | 16.37 |

## 证据

- `raw/`：P1–P8 日志、P4/P5 prepared 测量、progress.txt
- `sources/`：p58_decode_fast.py、p59_prepared.py
