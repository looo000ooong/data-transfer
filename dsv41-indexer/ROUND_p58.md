# p58 轮次：短 decode 的绑定优化接入正式入口

来源：`todo/p58/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4/5`（P2 首轮两次 507035，设备 4 复测）。

## 1. 结论先行

1. **`p58_decode_fast` 精度与语义全过**：P1–P8 独立精度通过；
   P4/P5 输出所有权（新旧输出不共享存储）与 lengths 原地更新均通过。
2. **正式入口确实提速**（同轮 validate）：
   - P4 22.07 → **19.94 µs（−9.7%）**；
   - P5 24.08 → **19.00 µs（−21.1%）**；
   - P1/P2/P3/P6/P7/P8 在噪声内。
3. **设备调度不变**：单次 trace 中 P4 两段 `main_kernel` 合计约 6.2–7.1 µs，
   P5 约 10.4–10.9 µs；CANN 的 `LightningIndexerV2` 为 9.28 / 11.51 µs。
4. **仍有 host 余量**：p58 正式入口 19.68 / 17.72 µs，同脚本 `bound`
   12.53 / 12.60、`reused` 7.28 / 9.97 µs。剩余约 7 µs 在分派、视图和分配。
5. **CANN 分母本轮漂移明显**：validate 的 P5 CANN 仅 14.10 µs，
   而 decode_submit 配对为 16.19 µs；P4 为 19.47 / 16.65 µs。
   比值按两套分母分别报告。

## 2. 精度与语义

| 变体 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P4 契约 | P5 契约 |
|---|---|---|---|---|---|---|---|---|---|---|
| p50_hist_register | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p58_decode_fast | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |

- 契约：新输出与旧输出 `data_ptr` 不同、旧输出值不变；lengths 原地修改后
  下一次调用生效。

## 3. 计时（µs，同轮 validate）

| case | p50_hist_register | p58_decode_fast | 变化 | CANN | 比值 |
|---|---|---|---|---|---|
| P1 | 14.66 | 14.61 | −0.3% | 17.17 | 1.175 |
| P2 | 231.48 | 231.08 | −0.17% | 217.70 | 0.942 |
| P3 | 440.25 | 441.07 | +0.19% | 395.70 | 0.897 |
| P4 | 22.07 | **19.94** | **−9.7%** | 19.47 | 0.976 |
| P5 | 24.08 | **19.00** | **−21.1%** | 14.10 | 0.742 |
| P6 | 22.35 | 22.65 | +1.3% | 19.48 | 0.860 |
| P7 | 21.91 | 22.14 | +1.0% | 22.14 | 1.000 |
| P8 | 21.58 | 22.06 | +2.2% | 19.69 | 0.892 |

## 4. P4/P5 三路径与 CANN 配对（`decode_submit.py`，µs）

| case | wrapped (p58) | bound | reused | CANN |
|---|---|---|---|---|
| P4 | 19.68 | 12.53 | 7.28 | 16.65 |
| P5 | 17.72 | 12.60 | 9.97 | 16.19 |

- 按配对 CANN：P4 16.65/19.68 = 0.846，P5 16.19/17.72 = 0.914。
- 正式入口已接近 `bound` 与 `wrapped` 之间，但离 `bound` 仍差约 7.1/5.1 µs。

## 5. 设备 trace（单次，µs）

| case | wrapped | bound | reused | CANN |
|---|---|---|---|---|
| P4 | 3.54 + 2.69 | 2.72 + 3.26 | 3.97 + 3.15 | LightningIndexerV2 9.28 |
| P5 | 7.22 + 3.21 | 5.96 + 3.72 | 7.04 + 3.60 | LightningIndexerV2 11.51 |

- TileLang 两段设备时间与 p57 一致；CANN 仍是单个融合任务。
- 差异集中在 host 分派/视图/分配与提交间隔。

## 6. 产物

- `runs/p58-develop/sources/`：p50_hist_register.py、p58_decode_fast.py
- `runs/p58-develop/raw/`：P1–P8 日志、P2 复测、P4/P5 契约与三路径日志、
  八份 `trace_view.json`（含 CANN）、progress.txt
