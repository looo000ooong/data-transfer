# dsv41-indexer 优化 TODO

按收益/风险排序。当前交付：`delivery/indexer_fwd_v41.py`（p37，P1–P8 0.63–0.87x）。
p38 已筛出可提升的候选，但交付尚未更新。

## 当前轮 p48

[p48 任务](todo/p48/README.md)。P1 融合核已通过精度，需移除 lengths 打包验证端到端。避免按地址缓存实时 lengths。P3 继续补同构建的向量阶段归因，全量验收 P1–P8。

## p47

[p47 任务](todo/p47/README.md)。p46 缩短 lengths 搬运仅约 0.5%，P3 的 AIV Vec 是最忙流水。优先实测 P1 的 M-split 恒等输出候选，并为 P3 区分归约与选取的实际向量成本。保留 P1–P8 全量验收。

## p46

[p46 设备任务与融合验证](todo/p46/README.md)。P1 恒等输出优先，P3 吞吐优先，八例逐一验收。设备任务条数须按 correlation 核实，P2 的 BroadcastTo 与混合核 C/V 双路可以分开观察。

## p45

[p45 执行说明](todo/p45/README.md)。先修设备采集命中，再从已运行的 M-split 行布局构建 P1 恒等输出。短 decode 需要 S=1 专用布局，p44 放宽 prefill 分派的失败不作为专用融合的性能结论。

## p44

[分形状融合任务](todo/p44/README.md)。p43 八例独立正确性通过，优先补完整设备时间、做 P1 单 launch。P2/P3 保留 M-split UB，P4/P5 比较短 decode 融合与并行度，P6–P8 评估分片融合加精确归并。

## p43

[统一候选和实卡测量任务](todo/p43/README.md)。先用修复后的交付路径与 p41 M-split UB 组合，统一 P1–P8 的独立正确性和完整设备时间。再用 msprof 逐段确认短 prefill、长 prefill 与 decode 的关键路径。p42 跨轮组件相减得到的 top-k 暴露比例退出决策依据。

## 当前轮 p41

任务、候选生成和上板命令见 [p41 执行说明](todo/p41/README.md)。

1. 先验证大 score kernel 的 Q 搬运和奇数行错误。P1 虽然逻辑宽度为 256，但 `rows >= QG`，实际走 `_score_kernel_big`。用独立 Torch 参考验 P1–P8。
2. 以 p40 `B_fix` 为性能对照，在 P2/P3 上先验证 M-split 行归属与 GM 路径，再测去掉跨 AIV 交接和 GM 中转。最终复测 P1–P8。
3. p40 的 offset 已生成不同 stage，P2/P3 墙钟基本持平。继续做显式 CV 双槽前，先收集 M-split 的 Fixpipe、AIV Vec 和整算子结果。
4. P1 测恒等 top-k 跳过前置 UB mask。P4–P8 同轮评估独立 top-k 的 int32 scatter 对照。八例分别记录正确性、P50/P90 与 CANN 耗时。

## p42 多缓冲和 CV 同步诊断

[p42 执行说明与 IR 审计](todo/p42/README.md)。p40 的 offset 只为 K 生成双版本，AIC 分支在下一组 GEMM 前还跑了仅含本核 barrier 的 top-k 空循环。先验证按核隔离屏障，再判断是否需要改 C→V 结果槽位。与 p41 一起保留 P1–P8 逐例验收。

## 待做

1. **评估修复后的 mixed**
   - mixed = score epilogue 的 `vaxpy` + topk `cap=min(CAP,n)`（n=2048 时 2048）
     + 逐 lane 最大值 + 跳过 `cl>K` 时的冗余尾部填充。
   - 历史端到端 P2 −7.2%/−7.6%、P3 −5.9%/−6.6%（两卡复现）。旧参考共享奇数行错误，待独立参考重验。
     topk 组件边界（cl=0/1/63/64/65/511/512/513/2047/2048）全过；
     contract nonmonotone/unmasked pass，negative fail（与 p37 相同）。
   - 提升后需以 CANN 口径重跑 P1–P8，确认不是只在 p37 相对口径上变快。
   - 可选叠加 `topk_copy` 的短搬运（组件 −9%，端到端 −3%），但需确认与 mixed 的
     UB 布局不冲突（topk_combined 证明简单叠加会互相抵消）。

2. **C2 负分数（正确性）**
   - p38 的 `signed_tilelang` 已在宽度 ≤2048 解决：有序 FP32 位模式二分找第 K 大阈值，
     再按索引输出并限制等值配额；contract 三条全过。
   - 限制：标量扫描，仅适合驻 UB 的短行；更宽的行仍走原路径。
   - 方向：把位模式阈值查找向量化，或对宽行用独立 reduce kernel 求阈值。

3. **解释 mixed 的非线性收益**
   - 单项 topk_cap +5%、topk_max 0、topk_fill 0，组合后 topk 组件 −10%。
   - 需要 msprof 的 UB 占用/带宽（Vec/MTE2）确认是布局/对齐还是少了 barrier。
   - 若确认是 cap 缩小带来的 UB 布局收益，可单独调 cap 而不改算法。

4. **topk 行间双缓冲**
   - p35 探针 copy-only 占 topk 24–29%；topk_copy 已把 copy 缩到可见长度，剩余空间更小。
   - 需先确认下一行 MTE2 与当前行 Vec 的实际重叠。

5. **score + topk 融合（p39 已跑通 B/C，待收尾）**
   - B/C 相对旧对照的计时为 P2 −23%、P3 −13%，该对照存在奇数行错误。原始版本有 AIV0/AIV1 对 scratch 的
     读写竞态，已用 subblock 屏障修复（`B_fix.py`/`C_fix.py`，代价 ~1%）。
   - 待做：修 A 的 `_score_kernel_big` 奇数行 bug 或换独立参考，重跑 P1–P8；
     再决定是否把融合路径纳入交付。
   - 仿真未完成；手动包 `/home/w00933195/p39-sim.tar.gz`，按 README 采集
     组 g topk 与组 g+1 GEMM 的重叠。

6. **修 score kernel 奇数行 bug（正确性，最高优先）——p41 已定位修复**
   - p40 的 CPU 独立参考在 P1（n=256）上暴露：所有奇数行 dense=0，偶数行正确；
     p37 交付同样复现。
   - **p41 `q_flat` 已修复**：大 score kernel 的 Q 参数改回二维连续搬运后，
     P1 dense 独立参考 max_abs 4.6e-5、topk pass；P2/P3 dense 也 pass。
   - 待做：把 `q_flat` 合入交付，并用 CPU 参考重跑 P1–P8 确认无回退。

7. **offset 流水（p40，已 lowering，收益中性）**
   - `C_offset` 在本机 TileLang `f31c019d` 成功生成两 stage offset 代码：
     score stage 1、topk stage 2，slot 循环 4 次，索引 `slot-1`/`slot-2`。
   - P2/P3 正确（含 NaN 污染），但性能中性（+0.24% / −0.28%）。
   - 生成代码中只有 `k_l1` 双缓冲，`a_ub`/`lg`/`ob` 仍单版本，AIV 顺序保持组间串行。真实 CV 重叠量待测。
   - 若要继续：把这些缓冲纳入多缓冲，让 topk(g) 与 score(g+1) 的 epilogue 真正交错；
     并按 slot 轮转 mode-1 flag id（InsertSync 有 flag 复用告警）。

8. **`m_split_ub` 作为 P2/P3 融合路径候选（p41）**
   - M-split 后每个 AIV 读写自己的整行，AIV 对屏障可移除；UB 版本每 AIV 暂存
     2 条完整行（16 KiB），去掉 GM 往返。
   - P2 237.02 µs、P3 457.97 µs；对 q_flat −15.2% / −17.3%，对 CANN 1.087x / 1.166x。
   - 待做：评估 UB 占用上限、更多 shape 适配、与交付接口整合。

## 已完成

- p33：mask kernel 重写、B>1 批处理、无效槽/offset/K%64/C=0。
- p34：mask 融进 topk、topk 按可见长度扫描、mask kernel 56 blocks、masked-vsts 确定性修复。
- p35：topk 平凡快路径（n<=1024 且 cl<=K），P1 0.62→0.80。
- p36：score 跳过不可见 causal tile（P2/P3 score −35%）；topk 扫描收窄到 ceil(cl/64)；
  修复 topk `cl<k` 的 uint16 回绕；修复 batched 补齐列 bug。
- p37：A/B 组件验证（端到端不变，定位 AIV 瓶颈）；C1 逻辑宽度、C3 组最大值进交付。
- p38：11 条候选筛选；mixed/topk_copy/topk_indices 端到端 −3%～−7%；signed_tilelang 解决
  ≤2048 负分数；score_unroll 证伪。
- p39：融合 score+topk 的 B/C 跑通（P2 −23%、P3 −13%）；发现并修复 AIV0/AIV1
  scratch 读写竞态；确认 C 的 `T.Pipelined(2)` 为 no-op；定位 p38 e2e 误判来自
  A 的奇数行 bug。
- p40：`enable_offset` 成功 lowering（score stage 1 / topk stage 2，slot 4 次）；
  正确性通过但性能中性；CPU 独立参考在 P1 暴露 score 奇数行 bug（p37 同样复现）。
- p41：`q_flat` 修复 P1 奇数行；`m_split_gm` P2 −7.4% / P3 −6.4%；
  AIV 对屏障可移除；`m_split_ub` P2 237.0 / P3 458.0 µs（对 q_flat −15%/−17%）；
  `scatter_indices` 在 P4–P8 中性。
- p42：审计确认只有 `k_l1` 双缓冲、AIC 空 top-k 循环、Fixpipe 等 AIV 返槽；
  隔离空循环被编译器挡住（`dup sid` / manual 模式）；用组件计时证明剩余成本是
  AIV 向量工作量（P2 topk 暴露 52%、P3 43%）；2 个 C→V 槽超 L0C 预算。
  本轮无新候选。

## p42 之后的口径统一

- 当前 P2/P3 用融合候选（1.09x / 1.17x），其余 shape 仍以 p37 交付为准。
- 下一步：把 `q_flat` 合入交付，修掉 P1 奇数行 bug，然后用同一模块重跑 P1–P8，
  得到单一口径的 8 个比值。

## p43 之后

- 当前单一口径候选 = `hybrid`：性能比（CANN/hybrid）P1 0.82、P2 0.91、
  P3 0.88、P4 0.91、P5 1.00、P6 0.90、P7 0.95、P8 0.91。
- 下一步：用 `profile_case.py` + `msprof op` 采 P2/P3 融合与 P4/P5 standalone
  的设备时间，确认 Python 摊销与设备时间的偏差。
- P4/P5 若设备时间仍接近 1.0x，则不做 decode 专用融合；P1 若第二次 launch/
  物理补齐占主导，再做 `C<=K` 单 kernel。

## p44 之后

- P1 恒等输出：需要先在 `_score_kernel_big` 的 `dual_copy` 列分片里拿到 `sid`
  （或改 MixedKernel），才能在 epilogue 直接写升序索引；torch 版更慢，不要用。
- P4/P5：融合 kernel 不支持 `S=1`；若要 decode 融合，需要独立的 decode 特化，
  不要靠放宽分派。
- 设备时间：先用完整调用 trace 确认真实 kernel 名与 launch 序号，再用
  `--kernel-name`/skip 精确选择；MSTX 在本机不可用。

## p45 之后

- P1：从 p41 M-split epilogue 起步，两个 AIV 各写一条 query，lengths 先 GM→UB，
  用 mode-1 M-split 输出映射确定各自行，恒等输出 VF + UB→GM copy，物理宽度 256；
  目标 3 次 launch → 1 次，设备时间回到 ~15.9 µs。
- P4/P5：设备时间已优于 CANN，不要再做融合；优先减少 launch（3→1/2）压缩
  span−busy（50.6/63.4 µs）。
- P2/P3：保留 M-split UB，按设备数据压 top-k 与下一组 GEMM 的交叠。
- P6–P8：保留长 K 分片；P6 的 top-k 单段 10.98 µs 是最大分段。
- 原始 trace 在 `/home/w00933195/p45-traces/`（约 4.5 MB，未入仓）。

## p46 之后

- P1：新写 P1 专用 kernel，用 p41 M-split 整行所有权，把有效 score、顺序索引、
  无效填尾写进同一 kernel；物理宽度 256；先离线核对行映射与 launch。
- P2/P3：AIV Vec 65.6% 是最忙段，优先减少 top-k 扫描/epilogue 的向量指令；
  compact_lengths 可合入，但收益仅 −0.5%。
- P4–P8：P4/P5 设备已优于 CANN，不要再融合；P6 的 top-k 单段 10.98 µs 单独采集。

## p47 之后

- P1：把 lengths 打包（vis/packed）移到算子外或做缓存，再按正式入口重测；
  kernel 设备时间已优于 CANN（15.38 vs 15.94）。
- P3：用 InstrTimeline/分阶段标记把 epilogue 与 selector 对应到同一构建，
  优先优化实测关键段；p46 的 AIV Vec 65.6% 仍是主要依据。
- P2/P4–P8：保持 hybrid 控制；P5 注意设备噪声，复测确认。

## p48 之后

- P1：`p1_live_lengths` 已兑现（14.82 µs，1.59x）；可合入交付并重跑 P1–P8。
- P3：按 Harness ascend950-device-profiling 采 InstrTimeline/分阶段，把 epilogue
  与 selector 对应到同一构建，优先优化实测关键段。
- P4/P5/P6：注意设备噪声，复测确认；P4/P5 设备已优于 CANN，避免牺牲 K 分片并行。

## p49 试验计划

- [p49 实测说明](todo/p49/README.md) 保留 p48 的 P1 专用入口作为交付候选。
- P2/P3 将 lengths 打包替换为原始 int32 的 M-split 短搬运，再隔离测试 UB 尾向量屏蔽条件。分别用干净 trace 量化调用和混合核开销。
- P3 单独采集带 `-g` 的 InstrTimeline 或 Source/PCSampling，把 AIV 向量和等待映射到 epilogue 与 selector。
- P4–P8 保留各自 decode 路径并全量回归。P4/P5/P6 慢样本需交错复测，若仍出现则采完整调用证据。

## p49 回传与 p50 待上板

- p49 的 P2/P3 4B lengths 路径精度失败，继续使用 P1–P8 全过的 `p48_control`。WSL 上两路 AIV 读取的行与写回行对应，工作机根因需要当次 ASC 才能判定。
- [p50 实测说明](todo/p50/README.md) 用原打包路径隔离测试 P2/P3 尾向量条件，并测试直方图缩放因子在寄存器复用，后者覆盖 P2–P8。
- P3 的 InstrTimeline 用正确的 packed 控制采集，独立取 C/V PipeTimeline；P6/P8 分别采独立 top-k 和完整调用，P1–P8 同轮精度与延迟回归。

## p50 回传与 p51 待上板

- p50 的 histogram register 版本全 8 例精度通过，P2 −2.76%、P3 −3.64%。P4 的墙钟与 P6 的比值遇到设备争用，保留原始样本并续测。
- [p51 实测说明](todo/p51/README.md) 以该版本为同轮对照，逐项测试 refinement 的 VF 合并与缩放复用，覆盖 P1–P8。
- P3 把截断的 InstrTimeline 用 PCSampling 和独立 PipeTimeline 补齐；P6–P8 同轮区分 top-k 设备时间与启动间隔。

## p51 回传与 p52 待上板

- p51 两条 refinement 合并候选全 8 例精度通过，P2/P3 无收益。继续用 p50 histogram register 作为同轮对照。
- [p52 实测说明](todo/p52/README.md) 将候选值缓冲的全量清零改为尾向量掩码清零。覆盖融合与独立 top-k，验证并列、64 槽边界及全部 P1–P8。
- P3 继续补采 C/V 归因。P6–P8 优先比较独立 top-k 时间，完整调用另报设备 busy 和 span。

## p52 回传与 p53 待上板

- p52 尾清零通过所有精度，设备时间和端到端中性。保留 p50。
- [p53 实测说明](todo/p53/README.md) 在 P6–P8 验证两级精确选择的分片收益与归并成本，全部八例留同轮回归。
- P3 补采 p50 的 PCSampling 与独立 PipeTimeline，为后续跨组 C/V 流水建立阶段和等待依据。

## p53 回传与 p54 待上板

- p53 的长 decode 分片原型精度通过，局部选择优化被归并和索引恢复抵消，保留 p50 平面选择器。
- [p54 实测说明](todo/p54/README.md) 在 P2/P3 隔离测试 score epilogue 的 4 头局部展开和双累加链。P1–P8 同轮回归。
- P3 继续采阶段和 C/V 等待。P4/P5 复测争用，P6–P8 用稳定设备复测长 decode。

## p54 回传与 p55 待上板

- p54 的四头展开回退、双链中性，继续用 p50。P5 / P7 同轮为 0.807× / 0.886×，P3 在 0.900× 边界。
- [p55 实测说明](todo/p55/README.md) 将融合选择器的逐 lane max 搬到独立 top-k，优先配对测 P5/P7 的 top-k、score 与启动间隔，八例同轮回归。

## p55 回传与 p56 待上板

- p55 规约改动全过且性能中性，保留 p50。P5 控制组 0.798×，P7 0.912×。P5 另测同两次设备提交下的缓冲预分配诊断。
- [p56 实测说明](todo/p56/README.md) 保留 P4 score 的 256 列 × 8 活跃 Cube 与 128 列 × 16 活跃 Cube 对照。
- 更细的分片先解决 32 lane 布局与每核任务数。晋升以 P4 score 内核及完整调用实测为准，并回归 P1–P8。

## p56 回传与 p57 待上板

- 16 活跃核的 N=128 版精度全过，P4 score 从 2.73 增至 2.96 µs，完整调用中性。保留 p50 的 N=256 路径。
- [p57 实测说明](todo/p57/README.md) 延续 P5 待测项并加 P4，通过普通入口、提前绑定、缓冲复用三路对照拆分开销。继续回归 P1–P8。
- p56 补回的 P5 预分配对照为 10.12 µs，公开入口 23.31 µs，两路设备时长接近；p57 新增同输入 CANN trace，核对实际分派、score→top-k 交接和提交开销。

## p57 回传与 p58 待上板

- p57 的 P4/P5 bound 分别为 12.83/12.99 µs，均仍分配鲜活输出；reused 为 7.47/10.00 µs。三路精度全过。
- [p58 实测说明](todo/p58/README.md) 将 P4/P5 的形状专用 JIT 绑定接入公开入口，保留独立输出与实时 lengths。P1–P8 同轮回归，并补 p57 缺失的 CANN trace。

## p58 回传与 p59 待上板

- p58 正式入口 P4 −9.7%、P5 −21.1%，八例精度和短 decode 输出所有权全过。作为新的公开入口对照。
- [p59 实测说明](todo/p59/README.md) 增加可显式复用的短 decode 绑定，每次仍生成独立输出。P4/P5 和 CANN 同脚本配对，其余用例保留公开入口回归。

## p59 回传与 p60 待上板

- p59 显式绑定 P4/P5 为 13.99/14.22 µs（1.158×/1.151×），八例精度全过。输入存储可复用时使用该可选入口，普通调用保留 p58。
- [p60 实测说明](todo/p60/README.md) 将设备 handle 提前绑定扩展到 P6–P8 的单 query 长 decode。检查真实 lengths、非连续回退和输出独立，全部八例同轮回归。

## p60 回传与 p61 待上板

- p60 的 P6–P8 均达到 CANN 的 1.0× 以上，成为新的公开入口对照。P3 同轮 0.898×，继续优先测这一点。
- [p61 实测说明](todo/p61/README.md) 将组可见长度判定移出 P2/P3 的 K tile 循环，比较混合核设备时间和同轮 CANN，八例全量回归。

## p61 回传与 p62 待上板

- p61 全八例精度通过，P3 普通调用和混合核设备时长均略增，保留 p60。P3 对照同轮约 0.898×。
- [p62 实测说明](todo/p62/README.md) 在 p60 上复测 p46 的 32B 对齐打包，核对 BroadcastTo 与混合核耗时是否分别受益。P1–P8 同轮精度与性能回归。

## p62 回传与 p63 待上板

- p62 精度通过但 P3 回退 1.43%，保留 p60。p62 同轮 p60 对照约 0.900×，需要复测稳定性。
- [p63 实测说明](todo/p63/README.md) 隔离测试不使用的上界写回和 refinement 除法，覆盖 P1–P8 与接近阈值的并列输入。

## p63 回传与 p64 待上板

- p63 两条候选均通过精度但 P3 回退，保留 p60，P3 同轮处于 0.899–0.901×。
- [p64 实测说明](todo/p64/README.md) 仅测试 P3 persistent pair 的跨块任务分布，核对最后一波及最慢块，八例全量回归。

## p64 回传与 p65 待采集

- p64 的 P3 三轮为 0.909–0.912×，较 p60 平均提速 1.25%，八例精度全过，晋升为新对照。
- [p65 实测说明](todo/p65/README.md) 比较 p60、p64、CANN 的 P3 per-core 时长、尾块与流水，补齐未回传的 Occupancy/PipeTimeline。八例同轮回归。

## p65 回传与 p66 待上板

- p65 同设备的 p64 最慢 AIC/AIV 短约 2.45 µs。对照 CANN 跨设备 PMU 只作阶段线索，下一轮优先区分 GEMM/Fixpipe/AIV 的交接和等待。
- [p66 实测说明](todo/p66/README.md) 保持 p64 P3 任务映射，测试融合 score 中两条 GEMM 和两次 Fixpipe 的发射顺序。八例同轮回归。

## p66 回传与 p67 待上板

- p66 两种同 tile 发射顺序均性能中性，保留 p64。
- [p67 实测说明](todo/p67/README.md) 按用户仿真分开检查 AIC 跨 tile K 预取和 AIV lengths 提前搬运。先核对同一构建的 DMA 地址、槽位和 WAIT，再测 P2/P3 边界及全部八例。
- p67 加入 P5 正对照，按同一仿真口径检查 L1 返槽、MTE2 自身忙时和 MTE2 与计算的交集。P1 单 K tile 另看组间输入预取。

## p67 回传与 p68 待验证

- p67 两版精度全过但 P3 分别回退 15.7% 与 6.4%，保留 p64。工作机 ASC 中 K offset 仍在当前步的消费代码之后发 K DMA，实际重叠缺少逐 pipe 证据。
- [p68 实测说明](todo/p68/README.md) 将 MTE2 掩盖不足按 P1–P3 跟踪，先试 P3。工作机只验精度、普通计时及 ASC；流水和后续带宽由用户单独观察反馈。

## p68 回传与 p69 待验证

- p68 八例精度通过，P3 从 435.38 µs 退到 478.05 µs。用户仿真确认下一块 K 的 DMA 仍等上一块 Cube 和 Fixpipe 都结束，空泡基本不变。继续用 p64。
- [p69 实测说明](todo/p69/README.md) 以 P5 为正对照，先在 P3 拆开验证 K tile 宽度与显式 L0 搬运。P1–P3 继续跟踪，工作机跑八例回归，仿真流水由用户观察。

## p69 回传与 P3 仿真核对

- P1–P8 精度全过。P3 的 `p69_n256` 三轮快约 2.4%–2.5%，晋升为当前最优。显式 L0 版回退约 9.8%。
- 用户观察到空泡随区段变化，先是连续两个计算块分别有空泡，之后常见两块一组、后块有空泡，后段又有四块连续与 MTE2 重叠。仿真视图只提供 [pipe 忙闲](todo/p69/README.md#回传后的-p3-仿真对齐)，已有描述足以确认局部重叠。具体 DMA 与同步依赖由后续 ASC 和受控对照检查。工作机无需补采流水。

## p70 待上板

- [p70 实测说明](todo/p70/README.md) 从 p69 最优出发，独立测试 P3 的 N128、P3 的 CV 交接双槽及 P2 的 N256 迁移。三版 WSL ASC 已生成，P1–P8 同轮回归。先按 P2/P3 边界和配对 p50/p90 选版，再对有收益的 P3 候选看 pipe 忙闲。

## p70 回传与 p71 同输入复测

- 晋升 `p70_p2_n256`。P2 两轮快 4.7%–5.0%，达到 CANN 的 0.987–0.991×。P3 stage3 单独快约 0.8%，N128 回退约 49%。
- 工作机 ASC 的 P3 stage3 仍写两个固定 UB 槽，区别在两组 GEMM/Fixpipe 的顺序和同步。WSL 观察到的 UB 奇偶交替未出现在工作机工具链的产物里。
- [p71 复测说明](todo/p71/README.md) 修复合并版在旧验证脚本中误用 512 K 的问题。先用相同的原始 256 K 配对复测 P1，再比较 P2/P3 和八例回归。主版本以复测结果为准。

## p71 已晋升，下一轮方向待定

- `p70_p2_n256_stage3` 为当前最优。P1 同输入换序复测持平，P1–P8 精度与 P2/P3 边界全过。P2 复测 218.97 µs，对 CANN 217.70 µs；P3 干净复测 421.42 µs，对 CANN 396.01 µs。P4 在本轮落后 1.33 µs，p70 的 CANN 分母有波动，先同设备复核。
- P3 优先讨论减少 AIV 工作。当前 fused score 将得分存入 UB，top-k 再扫可见 score 求最大值。候选是在现有 score epilogue 产出每个 256 列 tile 的最大值，top-k 聚合完整可见 tile 的摘要，尾 tile 沿用精确掩码扫描。保持打分、选择、N256 与 stage3，检查新增规约是否增加 Fixpipe 等待。与 p54 的 32 头展开和双累加链是不同改动。
- 备选是在工作机的 TileLang `f31c019d` 上显式对照 Fixpipe→AIV 结果槽数，确保生成代码体现该变化才上板。P4 可同步做低成本配对复测，稳定落后再对照现有 score、独立 top-k 与提交时间。工作机沿用普通计时与精度，八例同轮回归。

## p72 已定，先定位 MTE2

- [p72 实测说明](todo/p72/README.md) 先解释 P3 空泡及单次搬运耗时，并测 P1/P2 和 P5 score。已从归档提取 p64 的 P3 AIC GM→L1 704.13 MiB、MTE2 中位忙时 202.14 µs、活跃带宽 130.25 GB/s。用当前 p71 同设备计数和同通路参考核重测，再判断减少字节、改发射还是查供给。

## p72 回传与 p73 待上板

- P3 当前为 640.13 MiB、MTE2 中位忙时 202.06 µs、占 49.1%、活跃速率 119.2 GB/s。同卡参考为 97.1% 和 101.3 GB/s。P2 类似，优先改 MTE2 发射与 CV 交接，实测参考保留为可达带宽。
- [p73 实测说明](todo/p73/README.md) 测 P2/P3 动态可见循环，独立测试在此基础上的跨迭代 offset。WSL 已确认 ASC 里存在 K[t] DMA 与上一个 tile 的 GEMM 排在同一步。先跑零长度和变长边界，再做八例配对，胜出后补同设备轻量 PMU。

## p73 回传与机制核对

- P1–P8 及 P2/P3 边界全过。动态循环 P3 持平、P2 慢约 1%；offset P3 慢约 0.6%、P2 慢约 19%。继续以 `p70_p2_n256_stage3` 为当前最优。
- 工作机 offset 的 P2/P3 ASC 在稳态都把一段旧 tile 的 Fixpipe 等待和交接排在新 K DMA 之前。P3 还多一段 Fixpipe 与 AIV 的跨核等待。K DMA 仍早于上一 tile 的一路 GEMM，但实际发射和重叠未测。非仿射告警作为编译线索保留，尚无独立证据解释 P2 的 19% 回退。
- 下一次若继续验证预取，先在固定长度且完全可见的对照组内试仿射排程，并在工作机同版 ASC 核对新 K DMA 前的 K 槽等待与旧 Fixpipe 交接。若生成代码仍带着这段交接，先改排程再决定是否上板。此处记录讨论方向。

### P4–P8 跨轮性能核对

- p66 对照使用 `p64_pair_wave_reverse`，P4–P8 的 TileLang 绝对延迟均在约 18.7–19.9 µs。p73 最优对照在约 19.1–19.4 µs，P4 0.999×、P5 0.929×、P6 1.032×、P7 1.083×、P8 1.047×，比值为 CANN/TileLang。
- p64 与 p71 最优源码的差异都在 P2/P3 的 `_paired`/融合核，P4–P8 对应入口和内核源码相同。P5 的 TileLang 在 p70/p71/p73 为 19.01/18.97/19.08 µs，CANN 为 17.82/19.11/17.72 µs。P5 两轮落后约 1.2–1.4 µs，优先复核。P4 在 p71 的 0.933× 回到 p73 的 0.999×。
- 现有 TileLang p50 来自交错重复采样，CANN 则是单批 amortized 计时。后续固定设备和 CANN 构建，让 p64、当前最优和 CANN 在同一个重复采样环里交错，先测 P5，再保留 P4/P6/P7/P8 同口径结果。若 P5 差距稳定，可用轻量任务计时比较 score/top-k 两段和整次调用。无需采流水交集。

## p74 待上板

- [p74 复编与复测](todo/p74/README.md) 在工作机用 TileLang `f31c019d` 干净构建复跑当前最优源码。核对 P2/P3 ASC 与实际编译库，P3 同卡交错测 CANN，并跑八例回归。

## p74 回传与 p75 待上板

- [p74 结果](runs/p74-develop/RESULT.md) 确认三 K 槽和独立 AIV 分支。干净构建精度全过，P3 约 446 µs、P2 约 240 µs。该构建下 stage3 比 stage2 快约 4%，保留原算子作为对照。
- [p75 向量乘加](todo/p75/README.md) 已在 WSL 生成并核对 P2/P3 ASC。先做 P3 交错对照，同机追加一次全负 score 诊断。有稳定收益再完整回归。

## p75 回传与 p76 待上板

- [p75 结果](runs/p75-develop/RESULT.md) 确认向量乘加回退 7.5%–8.2%，保留原算子。已在实卡复现全负行越界。
- [p76 精确 top-k](todo/p76/README.md) 用整数排序键保留符号与并列语义，WSL 已生成 P2/P3 ASC。先验证有符号精度，再测 P3。

## p76 回传与 p77 待上板

- [p76 结果](runs/p76-develop/RESULT.md) 精确 selector 通过 P2/P3 全负、混合、全零、近并列与边界精度。P3 回退 8.8%–9.7%，原版继续作性能对照。
- [p77 分行选择](todo/p77/README.md) 对含负权重或行最大值非正的行用精确 selector，其他行延续原选择器。已用 WSL 验证 P2/P3 lowering，工作机先测精度和 P3 开销。

## p77 回传与 p78 最速验证

- [p77 结果](runs/p77-develop/RESULT.md) 有符号专项精度通过，P3 回退 4.7%–5.2%，未晋升。
- [p78 复现 PR33](todo/p78/README.md) 优先在 950PR 验证 P3 原生 FP8 和同拓扑 BF16，固定输入数值、排名和输出口径。WSL 已生成两份 ASC，工作机先跑精度抽样与交错计时。

## p78 回传与 p79 待上板

- [p78 结果](runs/p78-develop/RESULT.md) 同卡同分块 FP8/BF16 为 145.25/197.80 µs。p79 先验证在 BF16、FP32 排名和分数输出条件下能留下多少实现收益。
- [p79 复用验证](todo/p79/README.md) 用 PR33 的八行共享 K、Q 常驻 L0A 与 p76 精确选择器运行标准 P3。WSL 已生成并核对 ASC，工作机先过精度再交错计时。

## p79 回传与 p80 待上板

- [p79 结果](runs/p79-develop/RESULT.md) P3 精度两轮通过，p50 约 403 µs，比当前最优快 9.4%，追平同轮 CANN。候选只覆盖标准 P3。
- [p80 接入 P2/P3](todo/p80/README.md) 使用调用者传入的实时 `lengths`，保留 FP32 排名与值。P2/P3 ASC 已经 WSL 核对，工作机先做动态与有符号精度，再测 P2/P3 并按结果跑八例回归。

## p80 晋升与 p81 decode 待上板

- [p80 结果](runs/p80-develop/RESULT.md) P2/P3 动态长度与有符号精度通过，分别提速约 15.3% / 10.8%，均领先同环 CANN。八例回归后晋升。
- [p81 短 decode 与 PR33](todo/p81/README.md) 先测 P4/P5 的绑定收益与 PR33 单次提交诊断。WSL 已验证同槽位 FP8/BF16 ASC，P7 的同任务分片归并按需加测。

## p81 回传与 p82 单提交 P4 待上板

- [p81 回传](runs/p81-develop/RESULT.md) P4/P5 提前绑定 p50 15.32/14.33 µs，低于同轮 CANN 16.48/16.34 µs。PR33 的 P4 同布局 BF16/FP8 都约 7.1 µs，完整接口的当前基线为 `p80_live_qresident`。
- [p82 单提交 BF16 P4](todo/p82/README.md) 保留 FP32 排名和分数输出。WSL 已核对生成的 ASC，先做 P4 两轮精度和配对计时，晋升前走 P1–P8 回归。

## p82 晋升与 p83 待上板

- [p82 回传](runs/p82-develop/RESULT.md) P4 public 两轮降至 14.87/14.91 µs，较 p80 public 降约 26%，八例精度通过并晋升。P4 全量回归有一轮 CANN 为 12.43 µs，P3 回归 CANN 为 364.25 µs，两项在 p83 同卡复测。
- [p83 P5 BF16 单提交](todo/p83/README.md) 用 28 个 mixed block 均分 score tile，保留 FP32 排名及分数。WSL 已检查 ASC，工作机先做 P5 精度和两轮配对计时，并复测 P3/P4。P5 达到晋升条件再跑八例。

## p83 晋升与 p84 P3 归因

- [p83 回传](runs/p83-develop/RESULT.md) P5 public 两轮 p50 降至 14.55/14.49 µs，较 p82 下降约 18.2%，p50/p90 均领先 CANN，八例精度通过并晋升。P4 领先复现，P3 两组配对仍落后约 9%。
- [p84 P3 同卡归因](todo/p84/README.md) 固定同卡同构建，对照 p79 固定因果长度、p80 实时长度和 CANN，保留配对样本、工作机 ASC 与三组 `msprof op` 汇总，判定下一轮先改 score 交接还是精确选择。

## p84 回传与 p85 Fixpipe 交接验证

- [p84 回传](runs/p84-develop/RESULT.md) p80 实时长度比 p79 固定长度快约 1%，P3 仍比 CANN 慢约 9%。此次最大的设备结构差异是 Fixpipe，按 28 个 AIC 的中位数约 230/121 µs，活跃带宽约 165/314 GB/s。
- [p85 P3 加宽 FP32 交接](todo/p85/README.md) 实测 N256 单槽，并用 N128 单槽拆分加宽与缓冲槽变化。已在 WSL 核对 ASC，工作机跑两轮 P3、精度边界和少量 `msprof op` 汇总。

## p85 回传与 p86 FP32 交接布局

- [p85 回传](runs/p85-develop/RESULT.md) N256 单槽将 Fixpipe 活跃时间从 233 降至 137 µs，墙钟却退化约 84%。同宽 N128 单槽也退化约 24%。P3 保留 p80 双槽，本轮与 CANN 接近。
- [p86 P3 FP32 UB 行距](todo/p86/README.md) 保留 N128 和三个双槽，单项对比目的行距 128→144 FP32 元素。WSL 已核对 ASC，工作机先走 P3 精度、配对计时与少量 PMU 汇总。

## p86 回传与 p87 FP32 阈值桶精排

- [p86 回传](runs/p86-develop/RESULT.md) 新 UB 行距通过精度，两轮 p50 由 396.85/396.14 变为 397.63/397.24 µs，Fixpipe 活跃时间也略增。P3 保留 p80。
- [p87 P3 FP32 阈值桶](todo/p87/README.md) 借鉴 PR33 分桶，只精排阈值桶里的原始 FP32 键。WSL 已核对 ASC，工作机测精度、两轮墙钟与 AIV Vec 汇总。

## p87 回传与 p88 复用直方图计数

- [p87 回传](runs/p87-develop/RESULT.md) P3 稳定快约 3%，两轮 p50 为 384.32/383.98 µs，距同轮 CANN 仍约 19–22 µs。结合 [Roofline 补充分析](runs/p87-develop/P3_ROOFLINE.md) 和用户仿真观察，下一轮优先减 AIV 选择工作量。
- [p88 P3 直方图并列配额](todo/p88/README.md) 复用最后一轮 radix 的累计计数，移除输出前的整行计数扫描。对照 p80、p87、CANN，按工作机 ASC、精度和配对墙钟判断。

## p88 最快候选与 p89 八例晋升验证

- [p88 实卡回传](runs/p88-develop/RESULT.md) 修正版三轮 P3 p50 为 374.38–375.06 µs，较当前 p80 快约 5.4%。生成脚本已同步配额修正。
- [p89 八例回归](todo/p89/README.md) 接入 p88 P3，保留已晋升的 P4/P5 路径。八例精度通过、P3 稳定提速、其余无回退后晋升。超过 CANN 继续作为优化目标单独跟踪。

## p89 晋升与 p90 P3 / P7 双线

- [p89 回传](runs/p89-develop/RESULT.md) P3 已晋升 p88，八例精度通过，P3 快 5.3%–5.4%，距同轮 CANN 仍约 10–12 µs。
- [p90 P3 / P7](todo/p90/README.md) P3 先测两次 7 位粗分桶，候选已通过 WSL ASC。P7 先量完整接口绑定开销，再做 PR33 同提交平面与八分片对照，按结果选择完整 FP32 融合拓扑。

## p90 晋升与 p91 长 decode 收尾

- [p90 实卡结果](runs/p90-develop/RESULT.md) P3 晋升，约 354 µs，稳定领先独立进程 CANN 的约 363 µs。P7 的 PR33 BF16 单提交八分片比平面快约 1.31×，绑定只带来约 1% 收益。
- [p91 P6–P8 单提交精确分片](todo/p91/README.md) 用 FP32 局部 top-k 和归并替换长 decode 两提交，先跑三例和 P7 边界，通过后跑八例晋升回归。

## p91 回传与 p92 长 decode 字节 radix

- [p91 回传](runs/p91-develop/RESULT.md) 八分片精确路径通过精度，但三例 p50 回退约 13%–14%，暂沿用现有入口。
- [p92 长 decode](todo/p92/README.md) 参照 PR33/CANN 的字节直方图，p91 同拓扑换 4×8-bit FP32 精确选择并复用并列配额。先跑 4K 和 P7 对照，稳定提速后跑八例。

## p92 回传与 p93 P7 开销拆分

- [p92 回传](runs/p92-develop/RESULT.md) 4K 选择器快 13%–21%，整核仍约 21.1 µs，未晋升。
- [p93 P7 分配与分片就绪](todo/p93/README.md) 同卡测公开入口、工作区复用及预分配输出，配少量 device task 汇总。WSL 核对现有 flag 不支持任意 block 分组，分片局部就绪需改变 score 归属后再上板。

## p93 回传与 p94 公开工作区复用

- [p93 回传](runs/p93-develop/RESULT.md) P7 复用工作区、保留新输出后测得 15.50/15.43 µs，显著快于 p92 公开入口和 CANN。
- [p94 P6–P8 工作区](todo/p94/README.md) 公开入口比较一次性合并分配和按 stream 复用。覆盖新输入、实时长度、输出持有和跨 stream 验证。稳定提速后跑八例。

## p94 回传与 p95 P7 最终归并

- [p94 实卡](runs/p94-develop/RESULT.md) stream 复用正确，公开入口三例未稳定快于当前，未晋升。p93 每核 PMU 显示 p92 最终归并 AIV0 距整核结束最近。
- [p95 单独优化归并](todo/p95/README.md) 用 p90 桶内精排替换 p92 最终 4K 选择，仅测这一项的设备和公开收益。WSL 已核对两道交接和两种 radix 循环。

## p95 回传与 p96 PR33 字节筛选移植

- [p95 实卡](runs/p95-develop/RESULT.md) P7 预绑定两轮都只省 0.03 µs，公开入口由 20.53/20.34 变为 20.65/20.44 µs，当前为 18.56/18.51 µs。保留当前入口。
- [p96 P7 单提交对照](todo/p96/README.md) 将 PR33 的打包双字节粗筛用于八个局部选择和最终归并，在阈值桶内保留 FP32 精排。先在 P7 上同轮比较完整入口与预绑定。

## p96 回传与 p97 交付验收

- [p96 实卡](runs/p96-develop/RESULT.md) P7 预绑定 p50 降到 13.30/13.04 µs，较同轮 p92 快 11%–13%，工作机 ASC 与 WSL 一致。公开入口 20.89/20.44 µs，仍慢于当前的 19.10/18.54 µs，保留已晋升组合。
- [最优公开算子](DELIVERY.md) 汇总 P1–P8 的实际分发、历史对照与 p96 预绑定结果。[p97 验收](todo/p97/README.md) 对统一交付入口重跑八例精度和两轮配对性能。
