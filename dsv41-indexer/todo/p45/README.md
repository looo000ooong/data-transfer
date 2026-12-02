# p45 先确认设备调用链，再验证专用融合

冻结 p43 hybrid 为 P1–P8 对照。p44 的 msprof 实际采到输入 Cast，P1 TileLang 停在 lowering，P4/P5 放宽分派仍沿用 prefill 的行布局。三组都没有形成可用于判断融合性能的新 A/B。

1. **先拿到完整调用设备任务。** 复用 p43 的输入准备和调用边界。依 Harness 的 onboard-diagnostics，在预处理、预热和同步后开启单次原生 torch_npu profiler，记录整次调用和设备任务，导出 trace。先用 P2 和 P4 核对实际名称、stream 和阶段数，再补齐八例及 CANN。按实际 kernel/launch 选择 msprof 专项采集，避免按猜测的名称过滤。保留设备区间并集和首尾 span。
2. **P1 从 p41 已上板的 M-split epilogue 起步。** 两个 AIV 各写一条 query，用成对 GM 到 UB 搬运 lengths 和 mode 1 M-split 输出映射来确定各自行。长度先搬到 UB，使用已工作的恒等输出 VF 与 UB→GM copy。用物理宽度 256 验证直接输出，避免在原 N-split epilogue 中反推列基址。先离线验证 Fixpipe、两个 AIV 地址和输出 store，再跑 P1 独立参考。
3. **P4/P5 若设备数据支持，再做真正的 decode kernel。** 用 batch 与 K tile 显式分派，独立校验 S=1 的 Q/K 和 batch 索引。先用 P4 验 launch ABI 与语义，P5 验 16 batch 的并行度。P2/P3 保留已通过的 M-split UB，P6–P8 保留长 K 分片对照。每次晋升前用 p43 参考重测 P1–P8。
