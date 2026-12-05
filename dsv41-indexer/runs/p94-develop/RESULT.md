# p94 RESULT

## 结论

- `p94_public` 在公开入口按设备 + 当前 stream ID 缓存一块 160 KiB 工作区
  （最多 32 组），每次调用仍接收本次 Q/K/weights/实时 lengths 并返回
  独立输出；`p94_fresh_arena` 每次调用只分配一块同布局工作区。
- **复用确实省时间，但公开路径的 Python 开销把它吃掉了**：
  P7 p94_public 19.57/19.01 µs，p92_public 21.47/21.03（复用省
  **约 2.0–2.4 µs**），但 current 19.13/18.67，p94_public 仍慢
  **+2.3%/+1.8%**。
- **三例都没有稳定提速**：
  - P6：18.87/18.95 vs current 18.56/18.70（+1.7%/+1.3%）；
  - P7：+2.3%/+1.8%；
  - P8：18.95/19.16 vs current 19.02/18.62（−0.3%/+2.9%）。
  不满足 README 的“三例都稳定提速”，**不跑 full、不晋升**。
- **单工作区版本更慢**：p94_fresh_arena 22.62–23.54 µs，比 p92_public
  的多次分配还慢 **1.7–2.1 µs**；应保留多次分配布局。
- 与 p93 对照：p93 的 `p92_reuse_work` 15.50/15.43 µs 是在预计算 view、
  无 per-call stream 查询下测得的；p94_public 多出的约 3.5–4.0 µs 来自
  视图创建、`current_device()`、`is_current_stream_capturing()`、
  `current_stream(device)` 与缓存查找。下一步应压这部分公开路径开销。
- 精度全过：P7 动态长度、分片边界、负分数、并列、输出持有、同 stream
  连续调用、双 stream 独立工作区与独立输出全部 pass。
- ASC sha `cffed726…7440a`，与 p92 实卡记录一致。

## 计时（µs，p50 / p90，20 次/样本，16 轮）

### P7

| 轮 | current | p94_public | p92_public | p94_fresh_arena | CANN |
|---|---:|---:|---:|---:|---:|
| a p50 | 19.13 | 19.57 | 21.47 | 23.54 | 18.52 |
| b p50 | 18.67 | 19.01 | 21.03 | 22.69 | 17.48 |
| a p90 | 19.61 | 20.68 | 21.90 | 24.81 | 19.71 |
| b p90 | 18.83 | 19.92 | 21.43 | 23.03 | 18.05 |

### P6

| 轮 | current | p94_public | p92_public | p94_fresh_arena | CANN |
|---|---:|---:|---:|---:|---:|
| a p50 | 18.56 | 18.87 | 20.81 | 22.66 | 18.41 |
| b p50 | 18.70 | 18.95 | 20.94 | 23.01 | 18.20 |
| a p90 | 18.98 | 19.42 | 21.09 | 24.20 | 19.15 |
| b p90 | 18.96 | 19.72 | 21.27 | 23.30 | 19.10 |

### P8

| 轮 | current | p94_public | p92_public | p94_fresh_arena | CANN |
|---|---:|---:|---:|---:|---:|
| a p50 | 19.02 | 18.95 | 20.78 | 22.62 | 18.47 |
| b p50 | 18.62 | 19.16 | 20.92 | 22.70 | 18.22 |
| a p90 | 20.60 | 19.74 | 21.14 | 23.71 | 19.36 |
| b p90 | 19.37 | 19.94 | 21.20 | 23.08 | 18.63 |

- p94_public 相对 current：P6 +1.7%/+1.3%，P7 +2.3%/+1.8%，
  P8 −0.3%/+2.9%。
- p94_public 相对 p92_public：P6 −9.3%/−9.5%，P7 −8.8%/−9.6%，
  P8 −8.8%/−8.4%。
- p94_fresh_arena 相对 p92_public：P6 +8.9%/+9.9%，P7 +9.6%/+7.9%，
  P8 +8.9%/+8.5%。
- CANN/ours（p94_public）：P6 0.975/0.961，P7 0.946/0.920，
  P8 0.974/0.951。

## 精度与 stream 检查

- 五路 current、p94_public、p92_public、p94_fresh_arena、CANN 全部
  `correctness: pass`。
- P7：`same_stream_queued`、`two_streams`、`fresh_inputs`、
  `live_lengths`、`output_ownership`、`ties`、`signed` 全 pass。
- 双 stream 工作区地址不同，四个输出地址互不相同，结果各自正确。
- P6/P8 两轮反序精度全过。

## 归因

- 复用工作区约省 2.0–2.4 µs（p94_public vs p92_public），与 p93 的
  2.4–2.5 µs 一致。
- p94_public 相对 p93 `p92_reuse_work` 多约 3.5–4.0 µs，来自公开路径的
  视图创建与 stream 查询；这部分抵消了 kernel 收益。
- 单块 160 KiB arena 比多次分配慢 1.7–2.1 µs；保留 5 次分配布局。
- 下一轮方向：把 stream 键与 capture 检查移出每次调用（或由调用方
  显式绑定），保留复用工作区，再复测三例。

## 当前最优

- P3：`p90_radix7`（经 `runs/p90-develop/indexer_fwd_v41.py`）
- P5：`p83_decode.py`
- P4：`p82_decode.py`
- 其余（含 P6–P8）：`p80_live_qresident.py`
