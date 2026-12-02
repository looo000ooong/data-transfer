# p45 轮次：设备调用链与融合收益核对

来源：`todo/p45/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4`（设备 3 在本轮出现 507035，改用 4）。
候选冻结为 p43 `hybrid`。

## 1. 结论先行

1. **完整设备调用链已拿到。** 用原生 `torch_npu.profiler`（Level1 +
   PipeUtilization）包住一次完整调用，8 例候选与 8 例 CANN 全部导出并解析
   （设备区间并集 + 首尾 span）。
2. **我们的调用固定是 3 个 `main_kernel` launch**，CANN 是 1 个
   `LightningIndexerV2` kernel（2 个 stream）。两者 kernel 内 AIC/AIV 都重叠。
3. **P1 的差距就在第二次 launch。** 设备 busy 23.38 µs vs CANN 15.94 µs；
   三个 kernel 为 15.86 / 15.88 / 7.49 µs，最后 7.49 µs 是 top-k。
   去掉它即可回到 ~15.9 µs，与 CANN 持平。这直接支持 p45 第 2 项。
4. **P2/P3 设备层差距 0.91 / 0.80。** P2 busy 234.0 vs 213.5；
   P3 452.7 vs 362.4。P3 的 90 µs 差距比 Python 摊销看到的更大。
5. **P4/P5 设备时间其实比 CANN 更快**（5.70 vs 9.77；9.25 vs 11.00），
   墙钟差来自 launch 间隔：span−busy 为 50.6 / 63.4 µs，CANN 为 0。
   所以 P4/P5 不应再做融合，而应减少 launch。
6. **P6–P8 设备层已接近 CANN**（0.97 / 0.94 / 0.92），主要差在 launch 间隔。

## 2. 设备区间并集与首尾 span（µs）

| case | ours busy | ours span | ours kernels | CANN busy | CANN span | 性能比 (CANN/ours) |
|---|---|---|---|---|---|---|
| P1 | 23.38 | 42.0 | 3 | 15.94 | 15.94 | 0.68 |
| P2 | 234.0 | 328.9 | 3 | 213.5 | 213.5 | 0.91 |
| P3 | 452.7 | 540.2 | 3 | 362.4 | 362.4 | 0.80 |
| P4 | 5.70 | 56.3 | 3 | 9.77 | 9.77 | 1.72 |
| P5 | 9.25 | 72.6 | 3 | 11.00 | 11.00 | 1.19 |
| P6 | 17.39 | 57.2 | 3 | 16.84 | 16.84 | 0.97 |
| P7 | 17.35 | 61.5 | 3 | 16.27 | 16.27 | 0.94 |
| P8 | 17.13 | 53.7 | 3 | 15.74 | 15.74 | 0.92 |

- `busy` = 设备区间并集；`span` = 首尾 span（含设备上的阶段空档）。
- CANN 的 span 等于 busy：单 kernel、无阶段空档。
- 我们的 span−busy：P1 18.6、P2 94.9、P3 87.5、P4 50.6、P5 63.4、
  P6 39.8、P7 44.2、P8 36.6 µs，来自 3 次 launch 之间的主机/驱动间隔。

## 3. 逐 kernel 分解（ours，µs）

| case | kernel 时长 |
|---|---|
| P1 | 15.86 / 15.88 / 7.49 |
| P2 | BroadcastTo 3.40 + main_kernel 230.58 ×2 |
| P4 | main_kernel 2.91 ×3 |
| P5 | 6.02 / 6.04 / 3.21 |
| P6 | 6.38 / 6.41 / 10.98 |

- P2 的 `main_kernel` 两次是融合 kernel 的 AIC / AIV 两路，各约 230 µs，
  设备 busy 234 µs，说明两路已完全重叠。
- P1/P5 的第三次 launch 是 top-k；P6 的 top-k 反而最大（10.98 µs）。

## 4. 对 p45 后续项的判断

- **P1（第 2 项）**：值得做。按 README 从 p41 M-split epilogue 起步：
  两个 AIV 各写一条 query，lengths 先 GM→UB，用 mode-1 M-split 输出映射确定
  各自行，再用恒等输出 VF + UB→GM copy，物理宽度 256。目标是把 3 次 launch
  降到 1 次，设备时间回到 ~15.9 µs。
- **P4/P5（第 3 项）**：设备时间已优于 CANN，不需要融合；应减少 launch
  （3→1 或 2）来压缩 span−busy。p44 的放宽分派失败不作为融合性能结论。
- **P2/P3**：保留 M-split UB；下一步按设备数据压 top-k 与下一组 GEMM 的交叠。
- **P6–P8**：保留长 K 分片；top-k 是 P6 的最大单段（10.98 µs）。

## 5. 产物

- `runs/p45-develop/raw/device_summary.json`：8 例 × (ours/CANN) 的 busy、
  span、kernel 总时长、逐 kernel 时长与性能比。
- 原始 trace（16 份，约 4.5 MB）在 `/home/w00933195/p45-traces/`；
  未入仓（超过推送网关的单次体积限制）。
- 采集脚本 `/tmp/p45_trace.py`（基于 p43 `profile_case.py` 的输入准备）。
- 同时补交了 p44 的 msprof CSV（`runs/p44-develop/raw/P2-diag2/`），
  注意该 profile 命中的是预处理 `Cast` kernel，不是融合 kernel。
