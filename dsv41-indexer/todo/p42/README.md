# p42 多缓冲与 CV 串行诊断

本轮依据 p40 的 `lowering.tar.gz`。压缩包里的编译输入为 64 行、4 block 的缩小探针。Linux 最新测量若来自不同提交或 P2/P3 全量 shape，先复核对应设备代码。八例的正确性和端到端性能仍需逐例记录。

## 复核已存在的设备代码

在仓根执行：

```bash
python dsv41-indexer/todo/p42/audit.py dsv41-indexer/runs/p40-develop/lowering.tar.gz
```

`C_offset` 在 `AutoSchedule` 将 `kt` 排为 stage 1、`rnd` 排为 stage 2。实际设备代码有两个关键约束。

1. `C_offset/kernel.asc:284–304` 的 AIC 分支在重叠轮先进入 top-k 的 `rnd` 循环。它没有 top-k 数据计算，只有五条本核 `asc_sync()`，重复两次。下一组的 Q DMA 和 GEMM 在这些 barrier 后面。AIC 的 `asc_sync()` 等本核流水，单凭这一处不能判断 AIC 是否在等待 AIV。
2. `C_offset/kernel.asc:315–344` 的 Cube 路径在 GEMM 前等 `PIPE_FIX → PIPE_M`，Fixpipe 写 UB 前等两个 AIV 返还槽位。AIV 在消费 Fixpipe 结果后才返还 free flag。AIV 正在做 top-k 时，上一组占用的槽位可能仍有反压。这个等待是否占实际墙钟要看具体 trace 或受控对照。

`MaterializeMultiBuffer` 的 `tl.manual_multi_buffer` 在 B_fix 和 C_offset 都只有 `k_l1: 2`。这是 K 搬运双版本，`acc0/acc1` 与 `lg0/lg1` 是静态的两份计算区，每组复用，不能由此推断有跨组的 C→V 结果双槽。对照 TileLang `562cbc7c` 的 `examples/ascend/flash_attention/core.py`，该实现单独为 K/V、L0C、传给 V 核的 `S_ub` 声明版本数，再用 `enable_offset` 调度生产与消费。显式增加版本要配合正确的 owner loop、地址和事件。

## 单变量实验顺序

1. **先隔离 AIC 的 top-k 空循环。** 以 `C_offset` 为对照，把 top-k 内部屏障限定为实际执行该段的 AIV。对照仓内 `T.MixedKernel`、`T.Cube`、`T.Vector` 示例，先做最小 lowering 验证，再接入完整 kernel。保留跨 AIV 发布 scratch 的 mode-1 同步。验收看 AIC 分支里的空 `rnd` 循环是否消失，AIV 内部的实际 RAW 依赖是否仍被同步覆盖。先做 NaN scratch 检查，再测墙钟。
2. **若仍卡在 Fixpipe，才为结果通道建槽。** 先用 1 个 GEMM tile 做最小验证，声明与 tile owner 对齐的两个 C→V UB 槽，核对 IR 里是否出现不同地址、ready/free 事件和最后消费后的槽位释放。两个现有 L0C 累加器各 128 KiB，整组直接翻倍会把账面用量推到 512 KiB。优先缩短结果 tile 或复用现有 L0C 槽，并逐域检查容量。
3. **按时间线拆分两种等待。** 同一次调用里对齐 AIC 与两个 AIV，标出 `topk(g)`、`gemm(g+1)`、下一组首次 `PIPE_FIX` wait 和对应 free 事件。若无法采集时间线，用设备代码确认生成变化，并报告同轮端到端和管线忙时。

P1 优先保住短 prefill 精度与延迟，P2/P3 看融合路径的同步效果，P4–P8 按 p41 逐例保留 decode 对照。回传 P1–P8 结果、运行 commit、实际候选、完整 `InsertSync` / `MaterializeMultiBuffer` / `LowerScheduledTIR` / `kernel.asc` 和可用 trace。
