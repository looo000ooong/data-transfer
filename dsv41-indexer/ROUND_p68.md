# p68 轮次：P3 的 K DMA 先发射

来源：`todo/p68/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4/5/6`。对照 p64。
`p68_producer_first` 以 p67 的两个物理 L1 槽为基础，改用显式五步循环：
步 0 先填充，步 1–3 在源码中先发新 K 的 DMA 再消费旧 K，步 4 只排空。
AIV 保留 p64 的 lengths 搬运，隔离 AIC 变化。

## 1. 结论先行

1. **精度与语义全过**：P1–P8 独立精度通过；P2/P3 的 initial、
   in_place_update 全过。
2. **P3/P2 仍回退**：P3 435.38 → **478.05 µs（+9.8%）**，
   复测 434.22 → 476.90、434.56 → 476.55（均 +9.8% / +9.7%）；
   P2 230.58 → **252.04 µs（+9.3%）**。
   其余 shape 在 ±0.8% 内。
3. **生成代码确认部分前移，但未消除屏障**：新 K 的
   `asc_copy_gm2l1_nd2nz` 已位于旧 K 的两次 `ascend_gemm_l1` 之间，
   但前面仍有 `asc_sync_pipe(PIPE_MTE2)` 和
   `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, 0)`（MTE1 返槽等待）。
4. **lowering 报同步环异常**：`cross-iteration flag M->MTE2` 与
   `MTE2->M` 均报 `the synchronization ring is malformed`（p64 无此告警）。
5. **结论：不晋升，保留 `p64_pair_wave_reverse`。**
   回退幅度小于 p67_k_offset（+15.7%），但方向一致，仍未兑现重叠。

## 2. 精度与语义

| 版本 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 |
|---|---|---|---|---|---|---|---|---|
| p64_pair_wave_reverse | pass | pass | pass | pass | pass | pass | pass | pass |
| p68_producer_first | pass | pass | pass | pass | pass | pass | pass | pass |

P2/P3 edge（initial、in_place_update）：p68 全过。

## 3. 计时（µs，同轮 validate，p50）

| case | p64 | p68 | 变化 | CANN | 比例（CANN/p64） |
|---|---|---|---|---|---|
| P1 | 14.52 | 14.55 | +0.2% | 22.25 | 1.53 |
| P2 | 230.58 | 252.04 | **+9.3%** | 216.95 | 0.94 |
| P3 | 435.38 | 478.05 | **+9.8%** | 396.88 | 0.91 |
| P4 | 19.99 | 20.07 | +0.4% | 19.18 | 0.96 |
| P5 | 18.88 | 19.04 | +0.8% | 21.77 | 1.15 |
| P6 | 19.27 | 19.29 | +0.1% | 20.27 | 1.05 |
| P7 | 19.16 | 19.11 | −0.2% | 19.78 | 1.03 |
| P8 | 19.37 | 19.38 | +0.1% | 20.23 | 1.04 |

- P3 复测：p64 434.22 → p68 476.90；p64 434.56 → p68 476.55。
- 同轮 CANN：P3 396.88 / 396.17 / 396.09 µs。

## 4. 生成代码（P3 ASC）

- 文件：`raw/p68_producer_first-P3.asc`（36635 B），对照
  `raw/p64_pair_wave_reverse-P3.asc`（34813 B，+5.2%）。
- L1 两槽：生产写 `(tick & 1) * 65536`，GEMM 读 `((tick + 1) & 1) * 65536`，
  间距 65536 bf16，与 p67 一致。
- 发射顺序：两次 GEMM 之间出现
  `asc_copy_gm2l1_nd2nz(... (tick & 1) * 65536 ...)`；
  其前为 `asc_sync_pipe(PIPE_MTE2)` 与
  `asc_sync_wait(PIPE_MTE1, PIPE_MTE2, 0)`。
- 因此新 K 的 DMA 确实提前到旧 K 的计算窗口内，但仍被 MTE2 流水屏障
  和 MTE1 槽返还等待夹住，未形成稳定的 MTE2×CUBE 重叠。
- lowering 告警：`cross-iteration flag M->MTE2 / MTE2->M:
  the synchronization ring is malformed`，说明显式五步循环生成的
  跨迭代 flag 环不完整。

## 5. 判读

- p68 把 p67 的 offset 流水换成显式五步，回退从 +15.7% 收窄到 +9.8%，
  但仍是回退：新增的 `asc_sync_pipe(PIPE_MTE2)` 和 MTE1 返槽等待
  使 DMA 实际无法与旧 K 的 Cube/Fixpipe 并行。
- 同步环告警与性能回退同向，提示该写法在当前 TileLang 版本下
  不能安全地表达 producer-first 双缓冲。
- 按 README，本轮只做板上精度、普通计时与生成代码核对；
  P3 的逐 pipe 交集未采集，结论以计时和 ASC 顺序为准。

## 6. 产物

- `runs/p68-develop/sources/`：p64_pair_wave_reverse.py、p68_producer_first.py
- `runs/p68-develop/raw/`：P1–P8 日志、P2/P3 edge、P3 两轮复测、
  两份 P3 ASC、lowering 日志
- `RESULT.md`、`summary.json`
