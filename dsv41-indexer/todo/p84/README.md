# p84 · 定位 P3 约 32 µs 的差距

p83 已晋升 P5。P3 在设备 6 / 7 两组配对里分别是 397.09 vs 363.73 µs、396.49 vs 364.81 µs，当前 p80 路径约慢 9%。本轮先做同卡诊断。p79 是写死标准因果长度的对照，p80 在同一 BF16 八行复用拓扑中读取实时长度。两者都保留精确 FP32 排名、值和 padding。历史 p79 Fixpipe 约 250 µs，是否仍是当前差距的主要来源，以同轮计数和 ASC 核对。

WSL 已用固定构建重新导出两版 ASC，哈希与历史产物一致。p79 为 `052dc32b6c4a3e4fbd2ba7160621b39fd6e85e18c9089591cc8f3085d39b69e3`，p80 为 `9a6dc48e13811209dcbf3c9f1469344a10ea2ee38782a9208281cd1bf0d74bdb`。设备计时和 PMU 由工作机采集。

## 工作机执行

使用 TileLang `f31c019d7791c4d5c353ae34cc908ab1a7d7835c` dev build 和已验证可跑 P3 的 950PR/CANN 9.2 环境。两轮计时和三次 PMU 固定同一张卡。`507035` 再出现时保留完整栈和设备编号，换卡后从头重跑该组。

```bash
bash dsv41-indexer/todo/p84/run.sh /tmp/p84-p3
```

1. **ASC 和精度。** 导出 p79、p80 的工作机 P3 ASC，核对 M256×N128×K128、Q 在 K 循环外驻留、FP32 Fixpipe、动态长度读取、FP32 选择和缓冲槽。独立 Torch 检查两版的 top-k 值、索引顺序和 padding。
2. **配对计时。** 三版都使用同一 P3 标准因果输入、BF16 Q/K、top-512、返回值。正序、反序各起一轮，保留全部样本和 p50/p90。先回答 p79 和 p80 的差距，再看两者相对 CANN 的差距。
3. **计数。** 只采 p79、p80、CANN 各一次 `msprof op` 的 `Memory,PipeUtilization` 汇总。用 `OpBasicInfo.csv` 确认真正命中的核名和 block 数，记录 task、Cube、Fixpipe、AIV Vec、MTE1、MTE2、MTE3 和 GM→L1。默认核名为 `main_kernel`、`LightningIndexerV2`，若实际有后缀，可设 `TILELANG_KERNEL_NAME` 或 `CANN_KERNEL_NAME` 后换新目录重跑。工具只支持其中一部分指标时，回传计时和已生成的计数，以及采集失败日志。工作机无需采 PipeTimeline 或计算流水交集。

回传 `environment.log`、两份 ASC 与 `asc.sha256`、`P3-lower.log`、`P3-a.log`、`P3-b.log`、各 profiler 日志和 CSV。若要先回传计时，可加 `--timing-only`。

## 如何决定下一轮

- 若 p79 接近 CANN，而 p80 两轮都慢，优先对比组长度归约、循环控制及缓冲版本，做一个保留动态长度的针对性候选。
- 若 p79/p80 都慢，结合 ASC 与计数选首个方向。若差异集中在 Fixpipe 或搬运，先测 score 交接的单项候选。若搬运接近而 AIV Vec 偏重，先做选择阶段的受控实验，保持 FP32 排名与值。汇总计数用于定位线索，不能直接分解各阶段对墙钟的贡献。
- 本轮仅诊断 P3。后续候选先在 WSL 核 ASC，晋升前再跑 P1–P8 精度与性能回归。
