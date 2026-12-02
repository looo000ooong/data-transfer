# p44 分形状验证融合收益

按 Harness analysis → develop 执行。冻结 p43 的 q_flat、hybrid 与 CANN 构建。p43 只回传 Python 摊销，复用 [p43 采集入口](../p43/README.md) 给 P1–P8 逐例补独立正确性、完整调用设备区间并集、首尾 span 和真实 kernel 映射。详细 msprof 重放单列。WSL 用于 IR 和同步检查，正式速度在工作机验。

1. **P1 恒等输出单 launch。** C=K=256，归约后直接写 FP32 values 和升序 indices，按 lengths 填无效槽。沿用二维 Q 搬运，先保持物理 tile 验证去掉选择和第二次 launch，再试缩物理 tile。
2. **P2/P3 保留 M-split UB。** 相对双 launch 已省约 58/175 µs，距 CANN 22/55 µs。采同一构建的 Vec/Fixpipe 和实际同核配对时间线，定位 top-k 与下一组 GEMM 的交叠。按数据选择缩减选取工作量或调整结果槽。
3. **P4/P5 测短 decode 融合。** C=2048，分别是单请求和 16 batch。原 score 能沿 K 分块，整行融合可能损失核并行。做同轮控制，记录活跃核、每核任务、launch 间隙和墙钟。P5 持平 CANN 是回归门槛。
4. **P6–P8 保留长 decode 分片。** 32K 列采用每片 score + 精确 local top-k，再对候选精确归并。每片最多保留 K，维持全局索引与 tie 规则。先用最小候选比较并行度与归并成本。

按上述顺序先实现 P1，同时收集八例设备时间。CANN 核对混合核及实际是否触发 LD 归并。回传候选哈希、设备、实际阶段、原始时序和 P1–P8 独立结果。
