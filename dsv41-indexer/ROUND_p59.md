# p59 轮次：可复用的显式 decode 绑定

来源：`todo/p59/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4`。

## 1. 结论先行

1. **`p59_prepared` 精度与语义全过**：P1–P8 独立精度通过；P4/P5 输出所有权
   （新旧输出不共享存储）与 lengths 原地更新均通过。
2. **显式绑定兑现收益**（`measure_prepared.py`，同脚本同设备）：
   - P4：public 16.37 → prepared **13.99 µs**，CANN 16.20，比值 **1.158**；
   - P5：public 17.77 → prepared **14.22 µs**，CANN 16.37，比值 **1.151**。
   - 相对公开入口分别省 2.38 / 3.54 µs。
3. **公开入口保持 p58**：validate 中 `p59_prepared` 走同一公开路径，
   P4 19.93 vs 19.76、P5 19.19 vs 19.09，差异在噪声内；
   其余 P1–P3/P6–P8 也一致。
4. **设备调度不变**：仍是 p58 的 score + 独立 top-k 两段；本轮只把输入视图、
   JIT handle 绑定移到调用之前，每次仍分配新输出。
5. **CANN 分母本轮波动很大**（P4 13.09、P5 23.67、P1 24.20、P8 22.03），
   交付判断用 `measure_prepared` 的同脚本配对样本。
6. **结论**：调用方能稳定复用输入存储时，`prepare_short_decode` 可把
   P4/P5 降到约 14 µs；不能复用时仍用 p58 公开入口。

## 2. 精度与语义

| 变体 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P4 契约 | P5 契约 |
|---|---|---|---|---|---|---|---|---|---|---|
| p58_decode_fast | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p59_prepared | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |

- 契约：新输出 `data_ptr` 不同、旧输出值不变；lengths 原地修改生效。

## 3. 计时（µs）

### 3.1 显式绑定（`measure_prepared.py`）

| case | public | prepared | CANN | prepared 比值 |
|---|---|---|---|---|
| P4 | 16.37 | **13.99** | 16.20 | **1.158** |
| P5 | 17.77 | **14.22** | 16.37 | **1.151** |

### 3.2 公开入口回归（validate，同轮）

| case | p58_decode_fast | p59_prepared | CANN | 比值 |
|---|---|---|---|---|
| P1 | 14.50 | 14.64 | 24.20 | 1.669 |
| P2 | 230.98 | 230.44 | 217.35 | 0.941 |
| P3 | 440.66 | 440.96 | 395.82 | 0.898 |
| P4 | 19.76 | 19.93 | 13.09 | 0.662* |
| P5 | 19.09 | 19.19 | 23.67 | 1.240* |
| P6 | 22.53 | 22.61 | 18.97 | 0.842 |
| P7 | 22.49 | 22.44 | 21.88 | 0.973 |
| P8 | 22.46 | 22.44 | 22.03 | 0.981 |

- `*` 本轮 CANN 分母波动大（P4 偏低、P5 偏高），不作为交付判断。

## 4. 适用条件

- `prepare_short_decode(q, keys, weights, lengths)` 要求：
  P4 `q(1,H,D)/k(2048,D)/w(1,H)` 或 P5 `q(16,1,H,D)/k(16,2048,D)/w(16,1,H)`，
  连续 bf16 输入、fp32 权重、int32 lengths，默认 mask、offset=0。
- 输入存储稳定时可原地更新内容；替换存储/shape/布局需重新绑定。
- 绑定、metadata 与 JIT 预热在稳态计时之外；不能复用输入时仍用 p58 入口。

## 5. 产物

- `runs/p59-develop/sources/`：p58_decode_fast.py、p59_prepared.py
- `runs/p59-develop/raw/`：P1–P8 日志、P4/P5 prepared 测量、progress.txt
