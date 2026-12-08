# 实验

## E1（p2-port，C1）

- 目标：3.2 npuir → V4.1 bf16 main API 初版
- 结果：精度 12/12 通过；decode 1.6-8.7x，prefill ~0.53x
- 取舍：persistent 32 blocks 解决大 grid 崩溃；mask 独立 pass
- 证据：runs/p2-port/

## E2（p3-analysis，诊断）

- H1 q 重载：否决（C2 不变）
- H2 gemm：否决（去掉 gemm 时间不变）
- H3 epilogue bank 冲突：确认（1 头 144 vs 32 头 832；N-split 后 4.6-5.1x）
- H4 blk_n：确认（128→512 再 1.7-3.1x）
- 证据：runs/p3-analysis/

## E3（p4-develop，C2）

- 改动：N-split 布局 + blk_n=512
- 结果：12/12 精度通过；全部 ≥2.2x torch，decode 4.4-6.0x
- 证据：runs/p4-develop/

## E4（p5-baseline-cann，baseline 更新）

- 分母从 torch 换成 ops-transformer `lightning_indexer`（950 可跑）
- decode：C2 1.1-1.8x CANN；C2+topk 0.8-1.0x
- prefill：C2 0.08-0.28x CANN
- 证据：runs/p5-baseline-cann/

## E5（p6-develop，C3）

- 改动：block_Q=16 堆叠
- 结果：与 C2 持平（3142 vs 3100 µs @ pre-512-16k），不采纳
- 结论：差距是“全量 logits + 无融合 topk”的结构问题
- 证据：runs/p6-develop/

## E6（p7-roofline，瓶颈采集）

- 方法：ascend-roofline（MFU/BWU/条件 roofline）+ msprof op 全指标
- 结果：MFU 5.9%（22.2/378 TFLOPS）、BWU 2.8%；pre-1024-16k 实测 6199 µs vs 地板 364 µs（17x）
- msprof：AIV vector 88.9%（vf 0.0%、SIMT VF 88.9%）、Cube 12.1%、AIC MTE2 44.1%
- mask kernel 1075 µs（占 17%），该 case 无元素需 mask
- 结论：未到硬件瓶颈；瓶颈是 epilogue 标量归约 + mask 空转 + K 重搬
- 证据：runs/p7-roofline/

## E7（p8-develop，C4）

- 改动：SimdVF epilogue、按行 mask、K 常驻 L1 循环交换、ping-pong 双缓冲、grid 28 + 细粒度分块
- 结果：pre-1024-16k 6199 → 788 µs（7.87x），MFU 5.9% → 46%
- 精度：12/12 + 3 masked，max_abs ≤ 6.1e-5
- 分派：m>128 用 blk_n=512（C10），m<=128 用 blk_n=256 + K 常驻 L0B（C11）
- 证据：runs/p8-develop/

## E8（p9-develop，C5）

- 改动：block_Q=2（M=64 GEMM）、保持 256 宽 UB 行、工作单元按 m 分档细化、q 以 (m*h,d) 传入
- 结果：pre-1024-16k 788 → 543 µs（1.45x），MFU 46% → 67%
- cube 46.4% → 71.7%（忙时 382 µs ≈ 地板 364 µs）；MTE1 55.3% → 46.5%
- 失败方向：QG=4+blk_n=256（epilogue 慢 1.8x）、vmula 融合、T.unroll(h)
- 证据：runs/p9-develop/

## E9（p10-develop，C6）

- 目标：把 score 算子扩成真正的 indexer 输出（sparse_indices + sparse_values）
- 改动：新增 `indexer_fwd_v41_topk(q,k,w,compress_lens,topk=512)`，内部 score + `torch.topk`；输出 `indices [m,512] int32`、`values [m,512] fp32`
- 验证：与 `torch.topk(本算子 logits)` 逐元素一致；与参考 logits 的 topk 相比索引差异 0.02-0.03%（仅边界并列），values err ≤ 6.1e-5
- 实测（µs，score+topk vs CANN）：dec-512 37.1/36.3；dec-64k 48.5/54.0；pre-16-4k 43.2/47.7；pre-128-8k 85.6/74.9；pre-512-16k 563.5/280.8；pre-1024-16k 1069.8/517.9
- 结论：接口层完成；topk 占大 prefill 端到端 44-50%（torch.topk fp32 506 µs @ [1024,16384]）
- 已否决：把 topk 融进当前 score kernel（K 按行重搬 ~2 GB，回到 C2 量级）；bf16 logits 做 topk（values 误差 6e-5 → ~0.5）
- 待定路线：(A) 自研 topk kernel；(B) 保持 torch.topk；(C) block_Q>=64 + 每行 top-k 状态放 GM 的融合重构
- 证据：runs/p10-develop/

## E10（p12-develop，C7）

- 目标：落实 p11 头寸 #1，自研 topk kernel 替换 torch.topk
- 改动：新增 `topk_tl`（Ascend SIMD 直方图+3 级细化，56 AIV，CAP=8192），`indexer_fwd_v41_topk` 改为 score + `topk_tl`，输出升序 index
- 精度：abs-randn 6/6 set_ok；pre-512 0 错行；pre-1024 1 行并列值置换（valdiff=0）
- 实测（µs，端到端 vs CANN）：dec-512 35.6/35.0；dec-4k 37.4/45.5；dec-16k 52.4/47.1；dec-64k 86.3/61.4；pre-16-4k 41.0/63.5；pre-128-8k 104.5/82.6；pre-512-16k 473.4/271.1；pre-1024-16k 916.4/516.7
- 结论：topk 单算子比 torch.topk 快 ~1.5x，但端到端大 prefill 仍 0.56–0.68x；差距来自未融合（CANN 单 kernel score+topk，我们 logits 往返 GM）
- 已修复坑：bin0 选 bin、uint16 溢出、VST_VLD、vsel bool 源、并列补位
- 下一步：路线 C（融合）需 score kernel 持有整行 logits（block_Q>=64 重构）
- 证据：runs/p12-develop/

## E11（p33，mask 修复 + B>1 + 完备性）

- 背景：baseline shape 固定为 `/home/w00933195/test.md` 的 P1–P8（C=floor(L/r)，K=min(512,C)；prefill 行 i 可见 floor((i+1)/r)，decode 可见 C）；只做 bf16 indexer
- 改动 1（mask）：原实现对 n<tile 逐元素标量写，重写为整 tile 读入 UB → SIMD 掩码写 -inf → 写回；P1 600→44µs、P2 11968→518µs、P3 24402→1089µs
- 改动 2（B>1）：score kernel 增加 bsz，任务空间 bsz*nt*mchunks；新增 `indexer_fwd_v41_batched` / `indexer_fwd_v41_topk_batched`；batched 与逐 batch logits maxdiff 0、topk idx 一致；P5 303→27.7µs
- 改动 3（完备性）：kpad 编译参数修复 K%64；C=0 早退；offset；无效槽 -1/-inf
- 改动 4（填尾移入 kernel）：`_topk_kernel` 新增 `cl` 输入，压缩后按 `lane >= cl[row]` 用 `vcmp` 掩码写 -1/-inf；移除 host `_fill_invalid`（曾给 decode 多 3 次 launch ~25µs）
- 验证（新 `TILELANG_CACHE_DIR`）：valid<K 63 个 -1、val=-inf；K=511/512/256/100 尾正确；C=0 返回空；offset=128 有效索引 +128
- 实测（P1–P8，amortized µs，baseline/ours/ratio）：P1 21.0/47.4/0.44；P2 217.7/504.2/0.43；P3 396.7/1062.4/0.37；P4 25.7/50.2/0.51；P5 21.1/34.8/0.61；P6 20.9/39.6/0.53；P7 20.0/25.9/0.77；P8 19.4/26.2/0.74
- 结论：P1–P8 功能完备性补齐；性能差距是结构性的（topk/mask 各独立一遍），非调参
- 证据：`/tmp/p12/bench_spec.py`、`test_complete.py`、`test_batched.py`；详见 `ROUND_p33.md`

## E12（p33-develop，harness 优化 P1–P8）

- 目标：按 harness develop 节点优化 8 个交付 shape 的性能
- 起点分解：P2/P3 的 score 已超 baseline 全流程；mask 与 topk 各占一大块；decode 的 topk 固定开销明显
- 改动 1（bugfix）：p33 无效槽填尾用 masked `vsts`，掩码全 false（all-valid 行）时输出不确定；改 `vsel` + 无掩码 `vsts`。另：1 元素缓冲 `vld`+`vdupv` 取标量会读错，改 64 宽缓冲
- 改动 2：mask 融进 topk——64 宽 `clv_ub`，行载入 UB 后把 `lane >= cl` 写 `-inf`；`n<=32768` 时 topk 路径不再跑独立 mask kernel
- 改动 3：topk 只扫可见 chunk——`cnt_ub=ceil(cl/ch)`，三遍外层用 `T.serial(cnt_ub[0])`
- 改动 4：mask kernel 28→56 blocks（AIV 数），P2 128→74µs、P3 86→48µs
- 精度：test_complete + test_batched 全过；同输入连跑 3 次确定性验证通过
- 结果（µs，base/ours/ratio）：P1 21.0/33.6/0.62；P2 216.2/387.9/0.56；P3 399.2/819.7/0.49；P4 17.6/22.7/0.77；P5 18.9/25.6/0.74；P6 19.7/24.1/0.82；P7 20.7/23.8/0.87；P8 19.6/23.6/0.83
- 结论：decode 接近 baseline；P2/P3 仍受 score（1.37x/1.45x 地板）与 topk 限制，融合是唯一大方向
- 证据：`runs/p33-develop/`；详见 `ROUND_p34.md`

## E13（p34-develop，topk 平凡快路径）

- 目标：cl<=K 的行直接输出 0..cl-1，跳过 topk 的 max/直方图/细化/压缩
- 探针（topk 单算子 µs）：current/trivial/copy-only：P1 ~29/14/16.5；P2 142.8/34.6/42.0；P3 271.3/56.2/67.3
- 实现：`_topk_kernel` 增加平凡分支；**只对 n<=1024 编译**
- 关键：全 shape 打开时 P2/P3 完整路径因代码膨胀变慢（P2 +3.4、P3 +9.3µs），限制到小 n 后 A/B：P1 −7.3、P2 −0.6、P3 −0.7
- 精度：test_complete + test_batched 全过；3 连跑确定性一致
- 结果（µs，base/ours/ratio）：P1 20.4/25.6/0.80；P2 215.9/387.8/0.56；P3 398.2/821.8/0.48；P4 24.9/27.2/0.91；P5 20.2/25.5/0.79；P6 18.1/24.8/0.73；P7 21.4/26.0/0.82；P8 19.8/26.7/0.74
- 剩余方向见 `TODO.md`：topk 行间流水、P2/P3 score 结构、融合、decode topk
- 证据：`runs/p34-develop/`；详见 `ROUND_p35.md`

## E14（p36-develop，score 因果跳过 + topk 扫描收窄）

- 目标：按 todo.md 第 1/2/3 项优化 P2/P3
- score：`_score_kernel_big` 增加编译期 `use_vis` + `vis`（每行可见长度），按任务最后一行
  判断整块 `(b,kt,mc)` 是否可见；不可见则跳过 K load/GEMM/Fixpipe/归约
- score A/B（score-only 中位 µs）：P2 257.6→166.9（−35.2%）；P3 534.3→346.0（−35.2%）；
  可见区 maxdiff=0；GEMM 任务 P2 512→320、P3 2048→1280（37.5%）
- msprof op（每块平均 µs）：P2 dense cube 181.6/fixpipe 212.2 → causal cube 113.5/fixpipe 132.6；
  P3 dense cube 363.1/fixpipe 409.3 → causal cube 227.0/fixpipe 255.3；skip 后 fixpipe 成瓶颈
- topk：`scan` 编译期开关；`n<=32768` 时扫描缩到 `ceil(cl/64)`，只 mask 边界向量，
  rank 阈值改 `nvec*64-k`；只对 `S>1 且 n>=2048` 编译
- topk A/B（中位 µs）：P2 145.6→135.0（−7.3%）；P3 276.7→258.8（−6.5%）；P1 持平
- 正确性：cl=0/1/2/63/64/65/127/128/129/255/256/257/448/449/511/512/513/1023/2047/2048
  全 0 错行；P2/P3 全量 0 错行；n=32768 decode 0 错行；端到端 P2 抽样 10 行 0 错
- 发现并修复既有 bug：topk 在 `cl<k` 时 `nk=uint16(cp-k)` 回绕，输出错误且不确定
  （P2 两次运行 650/4096 行不同）；恒等路径扩到 `n<=32768` + rank 阈值修正后 0 错
- 修复 batched 补齐列 bug：总是传逻辑长度；C=513 负分数 `padded_selected=0`
- 结果（µs，base/ours/ratio）：P1 21.3/28.4–30.3/0.70–0.75；P2 216.8/293.5/0.74；
  P3 396.7/632.6/0.63；P4 0.77–0.93；P5 0.74–0.90；P6 0.61–1.16（噪声）；P7 0.86–0.96；P8 0.86–0.89
- 剩余方向见 `TODO.md`：score epilogue 重叠、topk 行间双缓冲、负分数行、融合
- 证据：`runs/p36-develop/`、`bench/raw/`；详见 `ROUND_p36.md`

## E15（p37-develop，topk 搬运收窄 / score 重叠 / 接口边界）

- 来源：`todo/p37/README.md` + 用户提供的 `probe.py`（P2/P3 组件 A/B + contract）
- 控制组（p36）：topk P2 123.9/P3 244.9µs；score P2 222.9/P3 339.9µs
- A（topk 只 copy `ceil(cl/64)*64`，动态宽度 DMA）：组件 P2 −13.1%、P3 −13.3%，正确性全过；端到端不变
- B（同 K tile 先发两组 GEMM 再 drain）：组件 P2 −28.6%、P3 −2.8%，可见区误差 0；端到端不变
- 关键结论：全流程临界路径是 **AIV 向量工作量**（score epilogue + topk 扫描），不是 Cube/Fixpipe/MTE2；
  B 把 score 的 AIV 压成 burst，吃掉跨 kernel 重叠；A 减的是被隐藏的 MTE2
- C1：apply_mask=False 用逻辑宽度 C（只排除物理补齐列），score 的 vis 同步用 C；contract 通过
- C3：非单调 lengths 的 score 剪枝改用组内最大值（`functools.reduce(T.max, ...)`）；contract 通过
- C2（负分数）：`(x-min)*127/(max-min)` 在 bisheng 报 `Unsupported scalar instruction in AIV loop`；
  已试单独 min pass、max+min 合并、`-vmax(-x)`、去 vci/vsel、去运行时分支，均失败；最小变体与报错已存档
- 结果（P1–P8 ratio）：P1 0.70、P2 0.74、P3 0.63、P4 0.63、P5 0.64、P6 0.22（噪声）、P7 0.87、P8 0.80
- 证据：`runs/p37-develop/`（attempts + raw JSONL）、`ROUND_p37.md`

## E16（p38-develop，11 条候选筛选）

- 来源：`todo/p38/README.md` + `run.py` / `variants.py` / `e2e.py` / `signed_select.inc`
- 控制组：Git `487001e` 的 p37 交付；每候选独占 cache，P2/P3 组件 + P1–P8 端到端
- 组件（候选/基线，P2/P3）：
  score_fma 0.955/0.999；score_unroll 1.470/1.446；
  topk_cap 1.050/1.050；topk_max 1.002/1.001；topk_fill 1.002/1.005；
  topk_indices 0.971/0.968；topk_copy 0.914/0.911；topk_combined 1.014/1.013；
  mixed score 0.953/1.000、topk 0.902/0.901
- 端到端（候选/p37，P2/P3）：
  score_fma 0.980/1.000；score_unroll 1.278/1.233；topk_cap 1.011/1.016；
  topk_max 1.001/0.999；topk_fill 0.999/1.003；topk_indices 0.971/0.966；
  topk_copy 0.972/0.966；topk_combined 1.003/1.003；mixed 0.928/0.941
- mixed 复测（设备 4）：P2 0.924、P3 0.933；topk 组件单跑 P2 −9.8%、P3 −9.9%
- 关键结论：
  1. mixed 是唯一大幅兑现到端到端的组合；单项 topk_cap +5%、max/fill 中性，组合后
     topk 组件 −10%，收益来自 UB 占用/布局的联合变化，不能线性外推。
  2. topk_copy（短搬运 + 部分向量边界 mask）与 topk_indices（int32 scatter）各约 −3% 端到端。
  3. score_unroll（`T.unroll(h=32)`）代码膨胀，组件 +47%、端到端 +28%，证伪。
  4. `topk_combined` = copy + cap + max，端到端 +0.3%，说明简单叠加会互相抵消。
- 契约：
  p37 nonmonotone pass / unmasked pass / negative fail；
  signed_torch 与 signed_tilelang 三条全过（负分数在 ≤2048 宽度解决）；
  mixed 与 p37 相同（negative fail）。
- 设备：首次 topk_indices 端到端在 P3 输入准备遇 507035 瞬时错误；换卡与重跑均全过，
  非确定性代码错误。
- 证据：`runs/p38-develop/`（summary、raw 两轮日志、sources）、`ROUND_p38.md`

## E17（p39-develop，融合 score+topk 的 B/C）

- 来源：`todo/p39/README.md` + `build.py` / `run.py` / `wrapper.inc` / `trace_one.py`
- A = p38 `mixed`（两次 launch 基准）；B = 每核两组、每组四条 query、融合
  GEMM/epilogue/整行 top-k；C = B 的外层两组改 `T.Pipelined(2, num_stages=2)`
- 正确性（独立 torch 参考 `relu(einsum(q,k))·w` + topk）：
  P2 A 2048/4096 坏行、B/C 0/4096；P3 A 4096/8192、B/C 0/8192。
  A 的坏行全是奇数行（`_score_kernel_big` bug）；p38 e2e 用 A 的 dense 作参考，
  因此把 B/C 误判为失败。
- 计时（p50，µs）：P2 A 356.1–356.7、B 274.3–275.3、C 274.1；
  P3 A 625.1–625.6、B 544.0–544.7、C 544.2。B/C 相对 A：−23.0% / −13.0%。
- **竞态**：epilogue 按列分写 `o`（每个 AIV 写每 512 列的 256 列），topk 按整行读；
  `asc_sync()` = 本核 `pipe_barrier(PIPE_ALL)`，不跨 AIV。预填 NaN 的 scratch
  连跑 6 次，原始 B 坏行 9/6/0/2/3/2。
- **修复**：`T.ascend_cross_core_set_flag(1, "PIPE_MTE3", 0)` +
  `T.ascend_cross_core_wait_flag(1, "PIPE_MTE2", 0)`，生成
  `asc_sync_subblock_arrive/wait`；修复后 6/6 次 0 坏行；代价 P2 +1.0%、P3 +1.2%。
- C 的 `T.Pipelined(2)` 未产生多缓冲：B/C 的 `device_kernel.asc` 逐字节相同。
- 生成代码：AIC 循环 GEMM+fixpipe；AIV 循环 epilogue→写 `o`→读 `o`→topk；
  跨组重叠只可能发生在 AIC(g+1 GEMM) 与 AIV(g epilogue+topk) 之间。
  CANN `ProcessTopK` 的 `CrossCoreSetFlag` 归还 `resMm1Local_` 槽，我们的融合
  kernel 没有等价握手，但 AIC 也不等 AIV，因此不是性能阻塞点。
- 仿真未完成（全量 P2 单核 30 分钟以上）；手动包
  `/home/w00933195/p39-sim.tar.gz`（sha256 `8f24dc6d…`），含 B/C/B_fix/C_fix、
  trace 驱动、解析脚本、README。
- 证据：`runs/p39-develop/`（sources、raw 日志、validate_P2/P3）、`ROUND_p39.md`

## E18（p40-develop，显式 offset 与 CV 流水）

- 来源：`todo/p40/README.md` + `run.py` / `lower.py` / `validate.py`
- 对照：`B_fix`（p39 融合 + AIV 对屏障）；`C_fix` = 外层 `T.Pipelined(2)`；
  `C_offset` = `C_fix` + `annotations={"enable_offset": True}`
- 构建：162，TileLang `f31c019d`（不是 WSL 的 `dceeb35e`）
- Lowering：
  - `C_offset` 成功生成设备代码；AutoSchedule 把 score(`kt`) 放 stage 1、
    topk(`rnd`) 放 stage 2；`C_fix` 只有 `num_stages`、无 offset，未重排。
  - LowerScheduledTIR：`for slot in T.serial(4, enable_offset=True)`；
    `if slot-2>=0` 做 topk、`if slot<2` 为 prologue、`if 1<=slot<3` 做 score；
    组索引 `(slot-1)`/`(slot-2)`。
  - `tl.manual_multi_buffer = {k_l1.data: 2}`：只有 K 的 L1 双缓冲；
    `a_ub`/`lg`/`ob`/`length_pair` 等均 1 版。
  - InsertSync 未拒绝；告警 `flag MTE3->MTE2: reverse ordering too loose to bound
    flag reuse`；显式 mode-1 AIV 对屏障保留在 score stage 末尾。
- 正确性/计时（p50）：
  P2 B_fix 279.12 / C_offset 279.77 µs（+0.24%）；P3 552.19 / 550.63 µs（−0.28%）；
  两者 correctness pass，C_offset 额外 3 次 NaN 污染 scratch 仍 pass。
  P4–P8（B_fix 回退路径）pass：35.0 / 28.4 / 22.8 / 22.6 / 22.8 µs。
  CANN amort：P2 218.02、P3 402.06 µs（C_offset 1.28x / 1.37x）。
- **P1 失败（既有 bug）**：P1 n=256 走 mixed 回退；CPU 参考显示所有奇数行
  dense=0（row1 col0 0.0 vs 38.67），偶数行正确；p37 交付同样复现。
  p38/p39 的自指参考掩盖了它。
- 结论：offset 能正确 lowering 且不引入错误，但只平移下标、未增加 AIV 并发，
  性能中性；要兑现重叠需把 score/topk 的 UB 缓冲也做多版本。
- 证据：`runs/p40-develop/`（sources、raw、lowering.tar.gz）、`ROUND_p40.md`

## E19（p41-develop，Q 搬运修复与 M-split）

- 来源：`todo/p41/README.md` + `build.py`；从 p40 `B_fix` 生成 5 个模块
- 构建：162，TileLang `f31c019d`，主跑设备 3，M-split 扩展设备 4
- **验证器阻塞**：`p40/validate.py` 的 `mods["B_fix"]` 在 p41 变体集上
  `KeyError: B_fix`；用 `mods[names[0]]` shim 后继续。
- **q_flat（Q 搬运修复）**：
  - P1 原版奇数行 dense=0（row1 col0 0.0 vs 38.67），q_flat 全部 ≤1.14e-5；
    P1 dense 独立参考 max_abs 4.58e-5，topk pass。
  - P1 计时 q_flat 25.73 / short_identity 25.79 µs，CANN 21.48。
  - P2/P3 dense 独立参考 max_abs 6.10e-5，pass。
- **m_split_gm**：
  - Fixpipe `asc_copy_l0c2ub(..., dual_dst_mode=1)`（0b01），目标偏移 0/16384；
    权重 `w[base + sid*32]`，score 写 `o[base + sid*2048 + kt*512]`，
    topk 读 `o[base + rnd*4096 + sid*2048]` → 每个 AIV 读写自己的整行。
  - P2 258.77 µs（−7.4% vs q_flat）、P3 518.17 µs（−6.4%）；污染检查 pass。
- **去掉 AIV 对屏障（nosync）**：P2 256.45、P3 514.10 µs（−0.9% / −0.8%），
  污染检查仍 pass。
- **m_split_ub**：每 AIV 在 UB 暂存 2 条完整行（a_ub 8→16 KiB），epilogue 直接
  vsts 到 a_ub，topk 直接读 a_ub，删除 o 的 GM 往返；生成代码已无 o 的
  gm2ub/ub2gm。P2 237.02、P3 457.97 µs；对 gm −8.4% / −11.6%，
  对 q_flat −15.2% / −17.3%，对 CANN 1.087x / 1.166x；污染检查 pass。
- **scatter_indices（P4–P8）**：全部 pass；相对 original P4 +0.5%、P5 −0.9%、
  P6 −1.7%、P7 −0.5%、P8 0.0%，基本中性。
- 证据：`runs/p41-develop/`（sources、raw、generated kernel.asc）、`ROUND_p41.md`

## E20（p42-develop，多缓冲与 CV 串行诊断）

- 来源：`todo/p42/README.md`；审计 `runs/p40-develop/lowering.tar.gz`。
- 审计：B_fix / C_offset 的 `tl.manual_multi_buffer` 均只有 `{k_l1.data: 2}`；
  `acc0/acc1`、`lg0/lg1` 是静态两份计算区，不是跨组 C→V 双槽。
  C_offset AIC 分支每 slot 先跑 `rnd<2`，只有 5 条本核 `asc_sync()`；
  Cube 在 GEMM 前等 `PIPE_FIX -> PIPE_M`，Fixpipe 写 UB 前等 AIV 返还槽位。
- 隔离 AIC 空 top-k 循环：
  - `C_offset_v.py`（仅 `T.Vector()` 包 topk）→ `dup sid`；
  - `C_offset_mk.py`（`T.MixedKernel` + `T.Vector()`）→ 同样 `dup sid`；
    根因 `src/ascend/ir.cc:458` 的 `Vector()` 无条件 `Var("sid")`，
    与 `MixedKernelLaunch` 的 `sid` 冲突；
  - `C_offset_explicit.py`（显式 `T.Cube()`/`T.Vector()`）→ flags 直接放 Vector
    报 cross-core sync 必须在 T.Task；包 T.Task 报 Nested T.Task；移到 kernel 层
    报 Cube 标量任务同时访问 UB 与 L1/L0（`T.dual_copy(acc, lg)` 的 `lg` 是 UB）。
  - 显式帧要求 `TL_ENABLE_AUTO_SCHEDULE=False`，需手写全部跨核同步。
- 结论：空循环不是瓶颈（p40 offset A/B P2 +0.24% / P3 −0.28%）。
  用 p41 `m_split_ub` 对照 E14 组件计时：
  P2 score-only 166.9 + topk-only 135.0 = 301.9，融合 237.02，
  topk 仍暴露 70.1 µs（52%）；P3 346.0 + 258.8 = 604.8，融合 457.97，
  仍暴露 112.0 µs（43%）。剩余成本是 AIV 向量工作量（与 E15 一致）。
- 双槽容量：2 累加器各 128 KiB，2 版本即 512 KiB > 256 KiB L0C；
  需先把结果 tile 缩到 64x256（2 x 2 x 64 KiB = 256 KiB）。
- 本轮无新候选；最优仍为 p41 `m_split_ub`：P2 237.02（CANN 218.03，1.087x）、
  P3 457.97（CANN 392.93，1.166x）。
- 证据：`runs/p42-develop/`（sources、raw、lowering、RESULT、summary）、`ROUND_p42.md`

## E21（p43-develop，统一候选快速验证）

- 来源：`todo/p43/README.md`；`build.py` 生成 `q_flat` 与 `hybrid`。
- `q_flat`：p41 的 Q 搬运修复作用于当前交付；`hybrid`：P2/P3 走 p41
  `m_split_ub`，其余六例走修复后交付。
- 精度：P1–P8 全过；P1–P3 dense 独立参考 max_abs 6.1035e-5。
- 同轮计时（p50 µs，hybrid / CANN，性能比 = CANN/hybrid）：P1 25.98/21.23（0.82）、
  P2 237.62/215.89（0.91）、P3 459.81/404.94（0.88）、
  P4 21.31/19.35（0.91）、P5 23.88/23.94（1.00）、
  P6 23.01/20.68（0.90）、P7 21.58/20.51（0.95）、P8 21.60/19.60（0.91）。
- **修正**：p41 变体集的 P4/P5 3.18x/2.93x 是缺 decode 快路径的构建差异，
  不是 launch/固定开销；修复后性能比 0.91/1.00。
- **作废**：p42 用 p36 组件时间相减得到的 topk 暴露比例（52%/43%），
  不同布局/工作分配不可相减。
- 待办：msprof 设备区间并集、逐 kernel 映射、PipeTimeline 尚未采集。
- 证据：`runs/p43-develop/`（sources、raw、RESULT、summary）、`ROUND_p43.md`

## E22（p44-develop，分形状验证融合收益）

- 来源：`todo/p44/README.md`。
- P1 恒等输出（C=K=256）：
  - torch `arange + where` 跳过 `topk_tl`：精度 pass，46.53 µs（hybrid 25.98，慢 79%）。
  - TileLang 恒等 kernel：`T.Parallel` 向量 store 触发
    `ScalarDcacheBypass: vector-valued buffer store not implemented`；
    `SIMD_VF` 内读 GM `cl` 被拒；`cl` 搬 UB 后 `vsts` 到 UB 仍触发同一 pass。
  - 根因：P1 走 `_score_kernel_big`，epilogue 用 `dual_copy` 按列分片给两个 AIV，
    写索引需要 `sid` 感知的列基址，而 `T.Kernel` 没有 `sid`。
- P4/P5 短 decode 融合（`hybrid_allfused.py`，n=2048/topk=512 全走 `_paired`）：
  - P2/P3 pass（236.78/460.32 µs）；
  - P4（B=1,S=1）launch 失败 `argsSize is invalid (0)`；
  - P5（B=16,S=1）结果全错（512/512 mismatch，max abs 96.3）。
  - 原因：`_fused_kernel` 行布局假设 `rows_per_tile=qg*gpt`、`rows_per_batch>1`。
- 设备时间：`msprof op` 无 MSTX 可运行，但 `--launch-count=1` 命中预处理
  `Cast` kernel（27.76 µs，56 blocks）；`--kernel-name=main_kernel` 未命中；
  `--launch-count=10` 280 s 超时。设备区间并集尚未完成。
- 统一候选仍为 p43 `hybrid`；性能比 P1 0.82、P2 0.91、P3 0.88、P4 0.91、
  P5 1.00、P6 0.90、P7 0.95、P8 0.91。
- 证据：`runs/p44-develop/`、`ROUND_p44.md`

## E23（p45-develop，设备调用链与融合收益核对）

- 来源：`todo/p45/README.md`；候选冻结 p43 `hybrid`。
- 采集：原生 `torch_npu.profiler`（Level1 + PipeUtilization，CPU+NPU），
  一次完整调用，`analyse_flag=False`，用 harness `profile_parser._parse_ffts_profile`
  解析设备区间并集与首尾 span。设备 4（设备 3 出现 507035）。
- 设备 busy / span（µs，ours vs CANN）：
  P1 23.38/42.0 vs 15.94/15.94；P2 234.0/328.9 vs 213.5/213.5；
  P3 452.7/540.2 vs 362.4/362.4；P4 5.70/56.3 vs 9.77/9.77；
  P5 9.25/72.6 vs 11.00/11.00；P6 17.39/57.2 vs 16.84/16.84；
  P7 17.35/61.5 vs 16.27/16.27；P8 17.13/53.7 vs 15.74/15.74。
- 性能比（CANN/ours busy）：P1 0.68、P2 0.91、P3 0.80、P4 1.72、P5 1.19、
  P6 0.97、P7 0.94、P8 0.92。
- 我们的调用固定 3 个 `main_kernel` launch；CANN 1 个 LightningIndexerV2（2 stream）。
  span−busy 即 launch 间隔：P1 18.6、P2 94.9、P3 87.5、P4 50.6、P5 63.4、
  P6 39.8、P7 44.2、P8 36.6 µs。
- 逐 kernel：P1 15.86/15.88/7.49；P2 BroadcastTo 3.40 + main 230.58×2；
  P4 main 2.91×3；P5 6.02/6.04/3.21；P6 6.38/6.41/10.98。
- 结论：P1 的差距就是 top-k 第二次 launch；P4/P5 设备已优于 CANN，墙钟差在
  launch 间隔，不应再融合；P2/P3 设备比 0.91/0.80；P6–P8 已接近 CANN。
- 证据：`runs/p45-develop/raw/device_summary.json`、`ROUND_p45.md`；
  原始 trace `/home/w00933195/p45-traces/`。

## E24（p46-develop，按设备任务拆分候选）

- 来源：`todo/p46/README.md`；控制组 p43 `hybrid`。
- `compact_lengths`：`cl_pack`/`length_pair`/expand 从 64 个 int32 降到 8 个
  （32B 对齐）。P2 237.28→236.13 µs（−0.49%）、P3 457.69→455.08 µs（−0.57%）；
  两者独立参考精度 pass。仍调用 BroadcastTo。
- P3 融合 kernel msprof（`--kernel-name=main_kernel`，设备 4）：
  `main_kernel, mix, 472.195 µs, Block Dim 28, Mix Block Dim 56`。
  PipeUtilization 均值：AIV Vec 0.656、AIC Fixpipe 0.538、Cube 0.499、
  AIC MTE2 0.505、AIV scalar 0.102、AIV MTE2 0.121、AIV MTE3 0.075。
  AIV 向量最忙，top-k 未完全隐藏（与 E15 一致）。
- P1 恒等输出未落地；方案为 p41 M-split 整行所有权 + lengths GM→UB +
  恒等 VF + UB→GM，物理宽度 256。
- P4–P8 沿用 E23 设备 busy：P4 5.70/9.77、P5 9.25/11.00、P6 17.39/16.84、
  P7 17.35/16.27、P8 17.13/15.74。
- 证据：`runs/p46-develop/`、`ROUND_p46.md`

## E25（p47-develop，P1 恒等融合上板）

- 来源：`todo/p47/README.md`；`build.py` 从 p43 hybrid 的 M-split score 生成
  `p1_identity`，固定物理 K=256，一次混合核写 FP32 values + 升序 indices。
- P1 精度 pass（512 行覆盖 cl 0–256）。
- P1 计时：hybrid 25.61、p1_identity 30.85、p1_identity_cached 24.98、
  CANN 22.49 µs。性能比分别为 0.878 / 0.729 / 0.889。
- 设备：`p1_identity` busy 15.38 µs（hybrid 23.38、CANN 15.94），
  span 168.14 µs；任务 BroadcastTo 2.62 + main_kernel 12.73/12.76。
  kernel 本体已达标，整次调用慢在 lengths 打包与 launch 间隔。
- `p1_identity_cached` 按 `compress_lens.data_ptr()` 缓存 vis/packed，
  重复调用不再触发 BroadcastTo，整次调用 24.98 µs。
- P1–P8（p1_identity）：P1 0.729、P2 0.915、P3 0.868、P4 0.884、P5 0.846、
  P6 0.859、P7 0.955、P8 0.947（CANN/ours）。P5 首次 61.54 µs 为噪声，
  复测 23.72 µs。
- 结论：p1_identity 可用，但需把 lengths 打包移出算子调用。
- 证据：`runs/p47-develop/`、`ROUND_p47.md`

## E26（p48-develop，P1 删除 lengths 打包）

- 来源：`todo/p48/README.md`；`build.py` 从 p47 `p1_identity` 生成
  `p1_live_lengths`，删除 host 扩展打包，`T.dual_copy(cl[row:row+qg], length_pair)`
  直接读实时 lengths。
- P1：p50 14.82 µs（CANN 23.57，性能比 1.59）；设备 busy 13.54、span 13.54，
  只剩 2 路 main_kernel（13.52/13.54），BroadcastTo 消失。
- 边界：sweep 0–256、相邻行不同（0,256,1,255,63,64,…）、原地修改 64→200 后
  重跑、两个独立 lengths tensor，全部 pass（值/升序索引/无效槽）。
- P1–P8（p1_live_lengths）：P1 1.59、P2 0.912、P3 0.860、P4 0.906、P5 0.815、
  P6 0.920、P7 0.909、P8 0.976（CANN/ours）。P4/P5/P6 首轮设备噪声
  （31.85/57.79/31.10），复测 21.15/23.84/21.68。
- P3 的 InstrTimeline/分阶段采集未做；p46 的 AIV Vec 65.6% 仍是依据。
- 证据：`runs/p48-develop/`、`ROUND_p48.md`

## E27（p49-develop，实时 lengths 移植到长 prefill）

- 来源：`todo/p49/README.md`；`build.py` 从 p48 `p1_live_lengths` 生成
  `p49_live_lengths` 与 `p49_mask_guard`（`cl_pack[row:row+2,0:64]` →
  `T.dual_copy(cl[row:row+qg], length_pair)`）。
- 精度：`p48_control` P1–P8 全过；`p49_live_lengths` P2/P3 fail
  （`invalid index` row=1063/563，奇数行）；`p49_mask_guard` P2 fail
  row=1066。P1、P4–P8 通过。
- 根因：融合选择器两路的行基址/列分片不等于「每 AIV 一行」的 M-split
  所有权；`dual_copy(cl[row:row+qg])`（qg=2）把相邻两行分给两路 AIV，
  奇数行用错长度。
- 尝试：`dual_copy(cl[row:row+1])` 报 `src [1] vs dst [1]`；
  `T.copy(cl[row:row+1])` 仍 `invalid index row=1`。
- 计时：P1 14.43/14.49/14.51 µs（CANN 20.11，1.39–1.40）；
  P4–P8 三变体一致。
- 证据：`runs/p49-develop/`、`ROUND_p49.md`

## E28（p50-develop，隔离选择器与直方图寄存器化）

- 来源：`todo/p50/README.md`；从 p49 `p48_control` 生成
  `p50_packed_guard`（仅在 `cl > K` 且尾向量有无效 lane 时标记 score）、
  `p50_hist_register`（`n <= 32768` 时在同一 VF 计算并消费直方图缩放因子）、
  `p50_packed_instr`（加 `-g` 保存 ASC）。
- 精度：control P1–P8 全过；guard P2/P3 与边界全过；hist P1–P8 与边界全过。
- 计时：hist P2 237.21→230.67（−2.76%）、P3 456.73→440.10（−3.64%）；
  P1 14.55→14.65；P5–P8 在噪声内。guard P2 236.47 vs 237.14（−0.29%）。
- ASC：`cl_pack` 索引含 `sid*64`、`out_idx/out_val` 含 `sid*512`，两路 AIV
  处理相邻行，与 WSL `b1950fcb` 一致；p49 的 4B 变体问题在短搬运/同步。
  hist 的 `vdiv` 与 `chistv2` 同 VF，扫描用 `vmul(x, inv)`。
- P3 InstrTimeline：474.08 µs / 28 blocks / 56 mix；VF 22.6% 指令时间，
  部分通道 1024 条/pipe 截断。
- 设备 trace：P4 5.0/75.0、P5 9.0/74.0、P6 16.9/127.8、P8 16.5/91.8 µs；
  长 decode topk 单段 10.6–10.7 µs。
- 证据：`runs/p50-develop/`、`ROUND_p50.md`

## E29（p51-develop，refinement 在 VF 内融合）

- 来源：`todo/p51/README.md`；从 p50 `p50_hist_register` 生成
  `p51_refine_fused`（每层 refinement 的直方图与 bin search 同 VF，去掉
  `cum` 的 UB 写回/回读与 PIPE_ALL）和 `p51_refine_operands`（再把 `lo`、`inv`
  留在寄存器，扫描复用 `iv`）。
- 精度：两变体 P1–P8 与 P2/P3 边界全过（首轮 507035，换设备复测）。
- 计时：P2 fused +4.27%、operands +0.36%；P3 fused +4.72%、operands +0.94%
  （相对同轮 `p50_hist_register`）。P1/P7/P8 在噪声内。
- ASC：`chistv2` 与 `vcmps_le(cum, …)` 同 VF，扫描用 `vmul(..., iv)`，
  `lon = vadd(lovb, …)`；P6 同样。融合确实生效，变慢来自调度/寄存器压力。
- 设备 trace：P4 busy 5.28/span 78.64、P6 16.93/84.05 µs，topk 10.81 µs。
- 结论：p51 不采用，保留 p50_hist_register。
- 证据：`runs/p51-develop/`、`ROUND_p51.md`

## E30（p52-develop，尾向量按需清零）

- 来源：`todo/p52/README.md`；从 `p50_hist_register` 生成
  `p52_compact_tail`：删除 scatter 前整块 `cap//64` 清零，只在
  `cnt % 64 != 0` 时用 `vcmp_ge(lanes, count)` 掩码清尾向量，并加 PIPE_ALL。
- 精度：P1–P8、`tail_check`（并列 + 511/512/513/543/575/576/577/639 边界）、
  P2/P3 边界全过（P2 首轮 507035，设备 5 复测）。
- 计时：P2 231.88 vs 231.91（−0.01%）、P3 441.62 vs 440.87（+0.17%）；
  P1 +1.25%、P4 +0.96%、P5 −1.48%、P6 −1.10%、P7 +0.80%、P8 +0.47%，
  均在噪声内。
- ASC：`vcmp_ge(lanes, count)` + `vsts_norm(zf, cv_ub[(cnt>>6)*64], missing)`，
  P3 两路 AIV 与 P6 独立 top-k 均生成；整块清零循环消失。
- 设备 trace：P6 busy 17.04/span 117.65（topk 10.85）、P8 16.93/63.19
  （topk 10.78）µs。
- 结论：p52 不采用，保留 p50_hist_register。
- 证据：`runs/p52-develop/`、`ROUND_p52.md`

## E31（p53-develop，长 decode 分片 top-k）

- 来源：`todo/p53/README.md`；`sharded_topk.py` 把 32768 列 score 行切成
  2/4/8 个连续 shard，各做 K=512 局部选择，再对拼接候选做同一选择器，
  用 add/cast/gather 恢复全局索引。
- 精度：P6/P7/P8 × 2/4/8 的 flat 与 sharded 全过；P6 ties（并列 +
  每片 513–521 候选）全过。
- 计时：P6 flat 12.34 vs sharded 32.87/33.84/58.41；P7 12.37 vs
  42.62/37.75/47.67；P8 12.32 vs 42.65/33.56/37.72。
- 设备分段：P6 局部 7.03（flat 11.39）+ 归并 3.35 + add 2.57 + cast 1.33
  + gather 1.91 = 16.18；P8 15.79 vs 11.46。
- 结论：局部选择可并行，但归并与索引恢复的代价超过收益，不实现分片归并；
  长 decode 保留平面选择器。
- 控制组：P1 14.71、P2 230.41、P3 441.41、P4 28.45、P5 28.67、P6 22.27、
  P7 22.73、P8 22.67 µs（P4/P5 争用）。
- 证据：`runs/p53-develop/`、`ROUND_p53.md`

## E32（p54-develop，score epilogue 调度）

- 来源：`todo/p54/README.md`；从 `p50_hist_register` 生成
  `p54_epilogue_unroll4`（32 头按 8 组 × 4 头展开）和
  `p54_epilogue_two_chains`（两个 16 头累加链交错后合并）。
- 精度：两变体 P1–P8 与 P2/P3 边界全过（双链改变相加顺序仍达标）。
- 计时：unroll4 P2 +16.2%、P3 +16.8%；two_chains P2 +0.10%、P3 +0.29%；
  P1/P4–P8 噪声内。
- ASC：unroll4 为 `for jg 0..8` + `#pragma unroll` 4 头；two_chains 为
  `accum0[8]`/`accum1[8]` + `for j 0..16` 双链 + 输出前 `vadd`。
- P3 PipeTimeline：441.38 µs / 28 blocks / 56 mix；AIC cube 0.532、
  Fixpipe 0.561；AIV vec 0.682；AIC/AIV 活跃 426.2/429.9 µs。
  `Source,PCSampling` 为空（无 kernel 数据）。
- 结论：p54 不采用，保留 p50_hist_register。
- 证据：`runs/p54-develop/`、`ROUND_p54.md`

## E33（p55-develop，独立选择器横向 max 规约）

- 来源：`todo/p55/README.md`；把融合选择器的 lane-wise max 移植到独立 top-k
  的 UB 常驻分支：扫描内 `vmax(macc, x)`，循环后一次 `vcmax(macc)`。
- 精度：P1–P8 与 ties（并列 + 64 边界）全过。
- 计时：P5 23.79 vs 23.58（+0.86%）、P7 21.75 vs 21.79（−0.22%）；
  P1–P4/P6/P8 在噪声内。P5 首轮 51.7/51.4、P7 32.3/31.5 为设备争用。
- ASC：`vmax` 在循环内、`vcmax` 在循环后；P7 横向规约 512→1 次。
- 设备 trace：P5 busy 9.29/span 90.40（score 6.11/6.09 + topk 3.18）；
  P7 busy 16.42/span 89.91（topk 10.27）。
- 结论：横向规约不是 P5/P7 的瓶颈；P5 差距主要是 launch/host 间隔。
  p55 不采用，保留 p50_hist_register。
- 证据：`runs/p55-develop/`、`ROUND_p55.md`

## E34（p56-develop，P4 score 列分片）

- 来源：`todo/p56/README.md`；`p56_p4_n128` 只把 `bsz=1、rows=1、n=2048`
  的 score tile 从 256 列改为 128 列（活跃 Cube block 8→16）。
- 精度：P4 dense score 2048 列 max_abs_error 3.05e-5；P1–P8 全过。
- 计时：P4 21.42 vs 21.39（+0.15%）；P1–P3/P5–P8 在噪声内。
- 设备 trace：候选 score 2.96/2.93 vs 对照 2.73/2.70 µs，busy 5.8 vs 5.44；
  更多 block 的并行收益被 Q/weights 读取和固定开销抵消。
- 结论：P4 保留 256 列 tile，不进入 64 列/28 核第二阶段。
- 证据：`runs/p56-develop/`、`ROUND_p56.md`

- P5 提交开销诊断：wrapped 23.31 µs vs prepared 10.12 µs；设备段
  9.73 vs 10.13 µs，差距全在 host 准备/提交；正式路径复用 workspace
  后有接近 10.1 µs（约 1.86×）的潜力。

## E35（p57-develop，P4/P5 封装、分配与提交开销）

- 来源：`todo/p57/README.md`；`decode_submit.py` 用同一 p50 源比较
  `wrapped`（公开入口）、`bound`（预绑定视图/JIT，仍分配输出）、
  `reused`（再复用调用者 workspace）。
- 精度：P4/P5 三路径与 P1–P8 控制组全过。
- 计时（p50）：P4 21.57 / 12.83 / 7.47；P5 22.99 / 12.99 / 10.00 µs。
  `bound` 省 8.6–10.0 µs，`reused` 再省 3.0–5.4 µs。
- 设备：P4 两段 6.3–6.9、P5 10.0–10.5 µs，三路径一致；差异全在 host。
- 结论：P4/P5 的差距主要是封装/分配/提交开销；优先 shape 专用绑定，
  调用方可持有 workspace 时用 reused。本轮不改正式入口。
- 证据：`runs/p57-develop/`、`ROUND_p57.md`

## E36（p58-develop，短 decode 快速分派）

- 来源：`todo/p58/README.md`；`fast_dispatch.inc` 追加到 p50 源，P4/P5
  （连续 bf16 输入、fp32 权重、int32 lengths、默认 mask、offset=0）进入
  shape 专用分派，按 `(batch, device)` 缓存 score/selector JIT handle，
  每次仍分配新输出。
- 精度/语义：P1–P8 全过；P4/P5 输出所有权（新旧不共享存储）与 lengths
  原地更新全过。
- 计时：P4 22.07 → 19.94（−9.7%）、P5 24.08 → 19.00（−21.1%）；
  其余噪声内。
- 三路径：p58 wrapped 19.68/17.72，bound 12.53/12.60，reused 7.28/9.97；
  配对 CANN 16.65/16.19 → 比值 0.846/0.914。
- 设备：P4 6.2–7.1、P5 10.4–10.9 µs；CANN 9.28/11.51 µs。
- 结论：正式入口采用 shape 专用分派；剩余约 5–7 µs 在分派/视图/分配。
- 证据：`runs/p58-develop/`、`ROUND_p58.md`

## E37（p59-develop，显式可复用 decode 绑定）

- 来源：`todo/p59/README.md`；`prepared.inc` 追加
  `prepare_short_decode(q, keys, weights, lengths)`，一次性绑定 P4/P5 的
  输入视图与 p58 JIT handle，返回可重复调用的函数；每次仍分配新输出。
- 精度/语义：P1–P8 全过；P4/P5 输出所有权与 lengths 原地更新全过。
- 计时（同脚本）：P4 public 16.37 → prepared 13.99（CANN 16.20，1.158）；
  P5 17.77 → 14.22（CANN 16.37，1.151）。
- 公开入口回归：p59 与 p58 一致（噪声内）；设备仍为 score + 独立 top-k。
- 适用条件：输入存储稳定、连续 bf16/fp32/int32、默认 mask/offset=0；
  替换存储/shape/布局需重新绑定。
- 本轮 CANN 分母波动大，交付判断用同脚本配对样本。
- 证据：`runs/p59-develop/`、`ROUND_p59.md`

## E38（p60-develop，长 decode 公开入口绑定）

- 来源：`todo/p60/README.md`；`long_decode.inc` 追加到 p59 源，P6–P8
  （单 query、32768 列、K=512、连续 bf16/fp32/int32、默认 mask/offset=0）
  按设备缓存 score/selector JIT handle，每次仍分配新输出。
- 精度/语义：P1–P8 全过；lengths 原地更新、旧输出保留、非连续 K 回退全过。
- 计时：P6 22.62 → 19.31（−14.6%）、P7 22.44 → 19.25（−14.2%）、
  P8 22.36 → 19.39 µs（−13.3%）；比值 1.009/1.034/1.031。
- P6 trace：base busy 17.22/span 87.74（topk 起点 77.04）；
  candidate busy 16.72/span 32.42（topk 起点 21.78）；CANN 16.29。
- 结论：收益主要来自提交间隔；P6–P8 采用 p60，P4/P5 保留 p59 显式绑定。
- 证据：`runs/p60-develop/`、`ROUND_p60.md`

## E39（p61-develop，融合 score 组长度守卫提升）

- 来源：`todo/p61/README.md`；`build.py` 将四条 lengths 读取与求最大值
  移到每组 K 迭代之前，循环内只比较 `kt*512 < group_max`；对照 p60。
- 精度/语义：P1–P8 全过；P2/P3 initial、in_place_update 全过。
- 计时：P3 439.85 → 442.02（+0.49%）、P2 230.65 → 231.19（+0.23%）；
  P1 14.68/14.66、P4 20.10/20.08、P5 19.18/19.30、P6 19.16/19.41、
  P7 20.57/20.15、P8 19.31/19.38 µs；其余在噪声内。
- P3 trace：主核 AIC/AIV 435.32 → 437.33 µs，AIC cycles 19.29M → 19.39M，
  AIV cycles 38.91M → 39.10M；无等待缩短。
- ASC：候选 `group_max` 在循环前，循环内仅 `kt*512 < group_max`；改写生效。
- 结论：无收益，不晋升；保留 p60_long_decode_fast。
- 证据：`runs/p61-develop/`、`ROUND_p61.md`

## E40（p62-develop，32B 对齐 prefill lengths 紧凑打包）

- 来源：`todo/p62/README.md`；把 p46 的紧凑打包移植到 p60：每行 lengths
  64→8 个 int32，保留每行独立 32B 段、host 打包、原始 `cl`、同一 AIV 行映射。
- 精度/语义：P1–P8 全过；P2/P3 initial、in_place_update 全过。
- 计时（P2/P3 三轮）：P3 对照 439.83/440.06/440.28 vs 候选
  446.22/446.17/446.49（+1.43%）；P2 230.68/231.65/230.88 vs
  232.57/232.40/232.17（+0.57%）；P1 14.64/14.66、P4 19.71/19.77、
  P5 18.97/19.02、P6 19.26/19.28、P7 19.14/19.25、P8 19.33/19.32 µs。
- P3 trace：BroadcastTo 3.84 → 3.64 µs；主核 AIC/AIV 433.06/433.09 →
  438.18/438.20 µs，AIC cycles 19.24M → 19.43M、AIV 38.82M → 39.20M。
- ASC：`cl_pack` 行步长 64 → 8 int32，单行搬运 256B → 32B；改写生效。
- 结论：更小的 lengths 搬运省下约 0.2 µs BroadcastTo，但主核多约 5.1 µs；
  不晋升，保留 p60_long_decode_fast。
- 证据：`runs/p62-develop/`、`ROUND_p62.md`

## E41（p63-develop，选择器写回与 refinement 除法）

- 来源：`todo/p63/README.md`；两个独立候选从 p60 出发：
  `p63_no_hi_store` 去掉初始 bin search 与 refinement 的 `hi_ub` 写回；
  `p63_refine_mul_scale` 把 `127 / step` 改为 `127 * iv`。
- 精度/语义：P1–P8 全过；P2/P3 initial、in_place_update 全过；
  near-ties（seed 63，n=2048/32768，641 项）三版全过。
- 计时：no_hi P3 440.29→456.46（+3.67%，三轮）、P2 230.51→237.88（+3.20%）；
  mul P3 440.14→452.82（+2.88%，三轮）、P2 231.21→238.65（+3.22%）；
  P1 14.72/14.55/14.64、P4 19.64/19.70/20.08、P5 18.47/18.62/18.51 µs。
- P6–P8 mul 三轮：P6 +1.0/+1.3/+0.2%、P7 +0.9/−0.2/+0.9%、
  P8 +0.8/+0.3/+0.5%，无稳定收益。
- P3 trace：主核 434.38/434.41 → 451.39/451.42（no_hi）、447.06/447.09（mul）；
  AIC cycles 19.27M → 20.15M / 19.94M。
- ASC：no_hi 不再生成上界 UB store；mul 为 `ivn = vmuls(iv, 127)`。
- 结论：两个候选都使主核变慢，不晋升；保留 p60_long_decode_fast。
  p60 对照 P3 约 0.899–0.901×。
- 证据：`runs/p63-develop/`、`ROUND_p63.md`

## E42（p64-develop，P3 persistent block 往返任务分配）

- 来源：`todo/p64/README.md`；`p64_pair_wave_reverse` 只在 P3（B=4、S=2048）
  融合核启用：偶数波原顺序，奇数波在本波有效范围内反向编号，最后一波按真实宽度反向。
- 精度/语义：P1–P8 全过；P3 initial、in_place_update 全过。
- 静态估算：每块 score K tile 176–190 → 180–188；可见元素 282384–317172 →
  292532–309392。
- 计时（P3 三轮）：对照 439.12/440.46/439.73，候选 433.77/434.61/434.51 µs；
  均值 439.77 → 434.29（−1.25%）；同轮 CANN 395.71/395.48/394.96，
  候选比值 0.912/0.910/0.909。
- 其余：P2 230.86→230.62（−0.10%）、P1 14.66→14.69、P4 20.18→20.31、
  P5 18.76→18.86、P6 19.23→19.30、P7 19.20→19.05、P8 19.09→19.05 µs。
- P3 trace：主核 433.80/433.82 → 430.64/430.66 µs，AIC cycles 19.283M → 19.255M；
  BroadcastTo 3.96 → 4.09 µs。未取得 per-core trace，只报主核总时长。
- ASC：候选在 pair 循环前生成显式标量映射，并带 `g < 8192` 范围守卫；
  ASC 比对照大约 2KB。
- 结论：晋升 p64_pair_wave_reverse；其他 shape 与 p60 一致。
- 证据：`runs/p64-develop/`、`ROUND_p64.md`

## E43（p65-develop，P3 最慢块与流水诊断）

- 来源：`todo/p65/README.md`；诊断轮，使用 p60/p64 现有构建，无新算子。
- 采集：p60 设备 4 `Default,PipeTimeline,Occupancy,Memory`；
  p64 设备 4 仅 `Default,PipeTimeline`（组合指标两次 507035）；
  CANN 设备 5，`--kernel-name="*LightningIndexer*"`。
- 每块总时长（µs，min/median/max）：
  p60 AIC 412.23/427.90/437.68、AIV 415.83/431.53/441.26；
  p64 AIC 417.28/423.67/435.23、AIV 420.76/427.31/438.80；
  CANN AIC 302.94/328.42/409.98、AIV 410.58/415.31/416.18。
- pipe 中位数（µs）：p60 cube 228.38/fixpipe 241.54/vec 293.01；
  p64 223.42/237.13/288.91；CANN 192.70/120.46/219.12。
- 结论：p64 只把尾部 max 缩短约 2.5 µs、median 约 4.2 µs，pipe 工作量不变；
  与 CANN 的约 70 µs 差距在每块 fixpipe（约 2×）和 AIV vec（+32%），
  不在任务分布。下一步应针对 fixpipe/vec 每块工作量。
- 八例：P3 440.68→435.17（−1.25%，0.910）、第二轮 439.41→434.06（0.910）；
  其余噪声内。
- 证据：`runs/p65-develop/`、`ROUND_p65.md`

## E44（p66-develop，融合 score 的 GEMM/Fixpipe 发射次序）

- 来源：`todo/p66/README.md`；两候选从 p64 出发，只改两条独立 GEMM 与两条
  Fixpipe 的先后：`p66_gemm_pair_early` 先两条 GEMM；`p66_fixpipe_pair_early`
  先两条 GEMM、再两条 L0C→UB，最后两段 epilogue。
- 精度/语义：P1–P8 全过；P2/P3 initial、in_place_update 全过。
- 计时：gemm P3 435.89→436.51（+0.14%），复测 434.44→435.05、434.96→435.44；
  fixpipe P3 434.81→434.85（+0.01%），复测 434.78→434.75；P2 均持平；
  其余 ±1.5% 内且方向不稳定。
- ASC：p64 对照已是 gemm(acc1)→gemm(acc0)→fixpipe(acc1)→fixpipe(acc0)；
  fixpipe 版只移动一条 `asc_sync_wait(PIPE_FIX, PIPE_M, 0)`；
  gemm 版交换两组 L0C/UB 角色与同步顺序，未产生新重叠。
- P3 trace：主核 428.76/428.79 → 429.68/429.70 µs（gemm），
  AIC cycles 19.228M → 19.311M；CANN 361.17/361.20 µs。
- Fixpipe 版 trace 两次 507035，未取得；按 ASC 判定同一调度。
- 结论：两候选都中性，不晋升；保留 p64_pair_wave_reverse。
- 证据：`runs/p66-develop/`、`ROUND_p66.md`

## E45（p67-develop，P3 两侧 MTE2 预取）

- 来源：`todo/p67/README.md`；两候选从 p64 出发：
  `p67_k_offset` 用 offset 流水把 K(k+1) MTE2 与 K(k) GEMM/Fixpipe 重叠；
  `p67_lengths_prefetch` 把同组两条 lengths 搬到独立 256B 槽并前移。
- 精度/语义：P1–P8 全过；P2/P3 initial、in_place_update 全过。
- 计时：k_offset P3 434.43→502.74（+15.7%）、P2 230.90→268.65（+16.4%）；
  lengths P3 434.69→462.61（+6.4%）、P2 230.70→242.66（+5.2%）；
  其余 ±1.2% 内。
- P3 trace：主核 427.26/427.28 → 496.82/496.85（k_offset）、
  457.08/457.11（lengths）；AIC cycles 19.19M → 22.00M / 20.42M。
- ASC：k_offset 生成 `kt&1` 生产槽、`(kt+1)&1` 消费槽，间距 65536 bf16；
  lengths 两条 256B 搬运前移到 kt 循环前；ASC 34.8KB → 53.2KB（+53%）。
- 结论：预取未兑现重叠，反而增加同步/阶段和代码体积；不晋升，保留 p64。
- 证据：`runs/p67-develop/`、`ROUND_p67.md`

### E45 补充：P5 正对照仿真

- `msprof op simulator --soc-version=Ascend950PR_9589 --launch-count=2`，
  `PipeUtilization,ResourceConflictRatio`，p64 源，P5（B=16,S=1,C=2048,topk=512）。
- score 覆盖 28 AIC + 56 AIV；top-k 仅 16 行，多数核空闲。
- AIC 中位（µs）：span 9.98、MTE2 8.79、CUBE 9.06、FIXP 9.05；
  MTE2∩CUBE 8.77、MTE2∩FIXP 8.77（约 99.8%）。
- AIV 中位（µs）：span 10.22、MTE2 9.31、VECTOR 5.02、MTE3 9.57；
  MTE2∩VECTOR 4.72（约 50.7%）。
- P3 设备：AIC MTE2 201.6 vs cube 228.4（88%），AIV MTE2 55.7 vs vec 293.0（19%）。
- P3 未跑仿真（成本）；P5 证明 AIC MTE2 可被掩盖，p67_k_offset 失败在新增同步/阶段开销。
- 证据：`runs/p67-develop/raw/sim-p5/`、`ROUND_p67.md` §5

## E46（p68-develop，P3 显式 producer-first K DMA）

- 来源：`todo/p68/README.md`；从 p64 出发，以 p67 的两个物理 L1 槽为基础，
  改显式五步循环，步 1–3 先发新 K 的 DMA 再消费旧 K，AIV 保留 p64 lengths 搬运。
- 精度/语义：P1–P8 全过；P2/P3 initial、in_place_update 全过。
- 计时：P3 435.38→478.05（+9.8%），复测 434.22→476.90、434.56→476.55；
  P2 230.58→252.04（+9.3%）；其余 ±0.8% 内。
- ASC：新 K `asc_copy_gm2l1_nd2nz` 位于旧 K 两次 GEMM 之间，
  但仍被 `asc_sync_pipe(PIPE_MTE2)` 和 `asc_sync_wait(PIPE_MTE1,PIPE_MTE2,0)`
  夹住；L1 生产槽 `(tick&1)`、消费槽 `((tick+1)&1)`，间距 65536 bf16；
  34813→36635 B（+5.2%）。
- lowering：`cross-iteration flag M->MTE2 / MTE2->M: the synchronization ring
  is malformed`，显式五步循环未生成完整的跨迭代 flag 环。
- 结论：部分前移已生效，但屏障与返槽等待使重叠未兑现；不晋升，保留 p64。
- 证据：`runs/p68-develop/`、`ROUND_p68.md`

## E47（p69-develop，P3 K tile 256 与 L1 槽早返）

- 来源：`todo/p69/README.md`；从 p64 出发，只改 P3 分发（batch=4, rows=2048）：
  `p69_n256` 把 K tile 512→256；`p69_n256_l0` 再把 K 显式搬到 L0B、
  Q 搬到 L0A，并在 L1→L0B 后立即通知 K 的 L1 槽返还。
- 精度/语义：P1–P8 三变体全过；P3 edge initial/in_place_update 全过
  （n256 首两次输入准备 507035，设备 6 复测通过）。
- 计时（P3）：n256 435.33→424.70（−2.44%）、433.62→422.88（−2.48%）、
  434.42→423.51（−2.51%）；CANN 398.74/398.14；性能比 0.917→0.940。
  l0 477.86/475.94/476.77（+9.8%）。其余 shape 与 p64 同路径，噪声内。
- ASC：n256 两个 K L1 槽各 32768 bf16，返槽通知仍在两次 256-GEMM 之后，
  tile 数 4→8；l0 单 K L1 槽，`asc_copy_l12l0b` 后、首条 `asc_mmad` 前返槽，
  但 L0B 单槽使下一次 L1→L0B 等上一 tile 第二条 MMAD，净回退。
- 结论：P3 收益来自 256 tile 粒度，不是 L1 早返；晋升 `p69_n256`。
  若要继续追早返，先把 L0B 做成双槽。
- 证据：`runs/p69-develop/`、`ROUND_p69.md`

## E48（p70-develop，P3 小 tile / stage3 与 P2 N256）

- 来源：`todo/p70/README.md`；从 p69_n256 出发，三候选分别改 P3 tile 宽度、
  P3 流水深度、P2 tile 宽度。
- 精度/语义：三候选 P1–P8 全过；P3/P2 edge（含 127/128/129/255/256/257）全过。
- 计时：
  - `p70_p2_n256` P2 230.94→220.07（−4.71%）、230.82→219.32（−4.98%），
    CANN 217.33/217.44，性能比 0.987–0.991；P3 不变。
  - `p70_p3_stage3` P3 424.93→421.49（−0.81%）、423.00→419.63（−0.80%）。
  - `p70_p3_n128` P3 632.54/630.95（+48.9%/+49.2%）。
- ASC：n128 两 K L1 槽、间距 16384 bf16、`gemm<64,128,128,128>`、16 tile；
  stage3 仍两槽两 GEMM，但两组 GEMM/Fixpipe 角色互换、少一条 `asc_sync()`；
  p2_n256-P2 两槽、间距 32768 bf16、`gemm<64,128,256,64>`、8 tile。
- 合并实验：P3/P2 收益可叠加，但 P1 14.8→25.0 µs（设备 5/6/7 复现），
  两改动单独均不影响 P1，原因未定位，不交付。
- 结论：晋升 `p70_p2_n256`；stage3 单独保留；n128 放弃。
- 证据：`runs/p70-develop/`、`ROUND_p70.md`

## E49（p71-develop，合并版 P1 复测）

- 来源：`todo/p71/README.md`；不新增算子，复测 `p70_p2_n256_stage3`。
- 根因：`todo/p40/validate.py` 的 `logical_p1` 列表未登记合并名，
  P1 收到补齐到 512 的 key，走了不同 dispatch；p71 已加入该名字。
- 复测：P1 顺序 A 14.58/14.62、顺序 B 14.49/14.71（base/merged），
  两版都进 P1 专用入口，配对持平；旧 +70% 结论作废。
- P2 218.67/218.60、218.87/218.97，CANN 217.70，比值 0.994；
  P3 干净复测 424.88→421.42（−0.81%），CANN 396.01，比值 0.940；
  P4–P8 噪声内；P2/P3 edge 全过。
- 结论：合并版同时保留 P2 约 −5% 与 P3 约 −0.8%，晋升为当前最优。
- 证据：`runs/p71-develop/`、`ROUND_p71.md`

## E50（p72-develop，P3 MTE2 空泡/忙时/有效带宽）

- 来源：`todo/p72/README.md`；`collect.sh` 采 Memory,PipeUtilization,L2Cache，
  设备 4，1650 MHz，对照 p71 的 `p70_p2_n256_stage3`。
- P3 AIC GM→L1：640 MiB、task 423.68 µs、任务带宽 1584 GB/s；
  MTE2 忙时中位 202.06 µs（49.1%），28 核 196.1–206.4 µs；
  每核活跃 119.2 GB/s（工具 111.0），L2 89.9%，946 指令/核、25125 B/指令。
- `copy-hot`（28 AIC 共享 4 MiB、64 KiB×64 步）：112 MiB、task 43.67 µs、
  任务 2692 GB/s、MTE2 占 97.1%、活跃 101.3 GB/s、L2 100%。
- 判读：P3 每活跃微秒的带宽已高于同设备参考，流量与静态 payload 一致；
  差距是忙时占比（49% vs 97%），即 DMA 之间的空泡，不是带宽或重复搬运。
- P2 同型（320 MiB、47.7%、121.6 GB/s、L2 89.9%）；P1 81.1 GB/s、
  P5 score 66.6 GB/s（任务短、冷启动）。
- 历史：p64 N512 704 MiB/202.1 µs/130.3 GB/s；CANN 608.68 MiB/203.9 µs
  （63.4%）/108.1 GB/s/1530 GB/s。
- 结论：下一步减少 MTE2 空泡/提高覆盖；不加宽 tile、不追带宽。
- 证据：`runs/p72-develop/`、`ROUND_p72.md`

## E51（p73-develop，可见长度驱动 score 流水）

- 来源：`todo/p73/README.md`；从 `p70_p2_n256_stage3` 出发：
  `p73_visible_loop` 每组算一次 group_max，只跑可见 tile；
  `p73_visible_offset` 再加 `enable_offset`。
- 精度/语义：两候选 P1–P8 全过；P3/P2 edge（全零组、末行有效、
  255/256/257、511/512/513、2047/2048、原地更新）全过。
- 计时：loop P3 −0.01%/−0.10%、P2 +0.87%/+1.01%；
  offset P3 +0.58%/+0.55%、P2 +18.9%/+19.3%。
- ASC：loop `kt < min(8, ceildiv(max(0,group_max),256))`；
  offset `kt < visible_tiles+2`，先发 K[kt] DMA 再算 K[kt−1] 一路 GEMM；
  lowering 报 `k_l1`/`acc`/`lg` non-affine 版本计算。
- 结论：去掉逐 tile 分支不解决空泡；变长循环破坏仿射版本计算，
  offset 明显回退。两候选都不晋升，保留 p71 最优。
- 证据：`runs/p73-develop/`、`ROUND_p73.md`

## E52（p74-develop，干净构建 TileLang 的代码生成差异）

- 来源：`todo/p74/README.md`；用 `/home/w00933195/tilelang` 干净重建的
  `f31c019d`（`PYTHONPATH` dev root），设备 4，源码 `p70_p2_n256_stage3`。
- 构建：HEAD `f31c019d`，加载 `build/lib/libtilelang.so` sha `4efe0a63…`，
  `libtvm_compiler.so` sha `466159c3…`。
- 代码生成差异：P3 K L1 `%3`（3 槽）vs 旧 `&1`（2 槽）；AIV SIMD VF
  分支复制成 AIV0/AIV1 两套（`simd_vf` 28→56）；P3 ASC 76012 B（旧 34797）、
  P2 ASC 71820 B（旧 32682）。
- 计时：P3 445.84/446.92（旧 421.42，+5.8%/+6.1%）；P2 240.13（旧 218.9，
  +9.7%）；P1 16.64（旧 14.49）；P4–P8 +2~6%。
- 新构建下 stage3 仍优于 stage2：449.41/448.19 vs 467.30/466.91。
- PMU：新构建 task 461.01 µs、MTE2 224.04（49.9%）、活跃 108.0 GB/s、
  任务 1456 GB/s、L2 89.8%；旧 423.68/202.06/119.2/1584。
- 结论：旧工作机库与干净构建不是同一份代码生成；新构建变慢来自 3 槽与
  AIV 双分支。当前最优仍是 `p70_p2_n256_stage3`，但性能比按新构建更新为
  P3 约 0.889、P2 约 0.907。
- 证据：`runs/p74-develop/`、`ROUND_p74.md`

## E53（p75-develop，prefill 加权归约改 vmula）

- 来源：`todo/p75/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 4，对照 `p70_p2_n256_stage3`，候选 `p75_vmula`。
- 改动：每个 head 广播一次权重，内层 `vadd(acc, vmuls(vrelu(xr), w))`
  改为 `vmula(acc, vrelu(xr), weight)`；tile、行分派、top-k 不变。
- 计时：P3 484.29/481.84 vs 447.51/448.07 µs（+8.2%/+7.5%），两轮顺序对调
  结论一致；同环 CANN 375.59/372.47。
- 精度：P3 两轮 pass；未跑 `--full`。
- 生成代码：P3 ASC 76012→76116 B，`vmula` 4 处（对照 0），diff 仅 4 处归约
  与每 `j` 一条 `vdup`；candidate ASC sha `3770292…3a322d` 与 README 一致。
- 全负 score 探针（既有问题）复现失败：首行 1024 可见 key 全负时选出
  ≥1024 越界索引，与本次乘加改动无关。
- 结论：单条 `vmula` 替换稳定变慢，候选不晋升；当前最优仍为
  `p70_p2_n256_stage3`，性能比 P3 约 0.889、P2 约 0.907。
- 证据：`runs/p75-develop/`、`ROUND_p75.md`

## E54（p76-develop，整数排序键修复有符号 prefill top-k）

- 来源：`todo/p76/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 4，对照 `p70_p2_n256_stage3`，候选 `p76_exact_radix`。
- 改动：仅 P2/P3 top-k。FP32 分数编码为单调 `uint32` 键（`+0`/`-0` 同键），
  每轮低于前缀的键入桶 0、高于入桶 127，数字占 1–64 桶；六轮共用全局秩；
  最后按阈值与并列计数从原行读回原始分数。
- 正确性：P2/P3 全负、混合、全零、近并列、变长行均与精确 Torch 秩一致；
  索引范围/严格递增/值逐位相等/padding `-1`/`-inf` 全过；P3 两轮 validate pass。
- 计时：P3 490.78/488.28 vs 447.20/448.72 µs（+9.7%/+8.8%），两轮顺序对调
  结论一致；同环 CANN 372.29/372.52。
- 生成代码：P2/P3 ASC sha 与 README 一致（`53b8622…`、`0fb445f…`），
  均含六轮整数键 histogram。
- 结论：整数分桶语义可用且修复了全负越界，但六轮 histogram 开销超过省下的
  行最大值/浮点除法/候选压缩，P3 稳定回退；候选不晋升，当前最优仍为
  `p70_p2_n256_stage3`，性能比 P3 约 0.889、P2 约 0.907。
- 证据：`runs/p76-develop/`、`ROUND_p76.md`

## E55（p77-develop，按行分流保留精确 top-k）

- 来源：`todo/p77/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 4，对照 `p70_p2_n256_stage3`，候选 `p77_signed_fallback`。
- 改动：仅 P2/P3 top-k。行最大值扫描后读取该 query 的 32 个头权重，`vcmin`
  检查含负权重，并结合行最大值 ≤0 生成按行守卫；命中走 p76 精确排序键
  selector，否则沿用原选择器与输出顺序。
- 正确性：P2/P3 全负、混合、全零、近并列、变长行均与精确 Torch 秩一致，
  索引范围/严格递增/值逐位相等/padding 全过；P3 两轮 validate pass。
- 计时：P3 470.84/469.09 vs 447.41/448.16 µs（+5.2%/+4.7%），两轮顺序对调
  结论一致；同环 CANN 372.64/375.29。
- 生成代码：P2/P3 ASC sha 与 README 一致（`8c8fe50…`、`9b98c3c…`），
  含 `vcmin` 权重检查、按行选择分支与精确 histogram。
- 结论：按行分流保留了 p76 修复，但每行新增权重读取、`vcmin` 守卫、分支与
  两套选择器代码，普通行仍有约 4.7–5.2% 固定开销；候选不晋升，当前最优仍为
  `p70_p2_n256_stage3`，性能比 P3 约 0.889、P2 约 0.907。
- 证据：`runs/p77-develop/`、`ROUND_p77.md`

## E53（p78，PR33 同分块 FP8 vs BF16）

- 来源：`todo/p78/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 4，PR33 `7fbf0b3`，形状 B4/S2048/C2048/topk512。
- 两版同一 M256×N128×K128 分块，仅 Q/K 存储类型不同（FP8 vs BF16），
  均返回索引、按 BF16 排名。
- 精度：两版抽样 pass（短前缀、跨 512 边界、长行；索引合法唯一，
  分数集合与 BF16 排名逐元素一致）。
- 计时 p50：FP8 145.25 µs、BF16 197.80 µs，FP8 快 1.36×；
  p90 149.47 / 198.47。
- PMU task：FP8 148.49、BF16 204.08 µs；Cube 90.61 vs 181.22（2.0×），
  Fixpipe 128.08 vs 199.56（FP8 占 88.7%），MTE2 138.33 vs 190.44，
  GM→L1 5568 vs 11136 KB。
- 生成代码：FP8 `c97f6a0c…`（126080 B）、BF16 `01e5b345…`（119776 B），
  与 README 预验证一致；MMAD 分别为 `fp8_e4_t` / `bfloat16_t`。
- 结论：FP8 在 Cube 上兑现 2×，但端到端被 FP32 分数搬运/Fixpipe 限制在
  1.36×；本轮为诊断，不晋升，最优仍为 `p70_p2_n256_stage3`。
- 证据：`runs/p78-develop/`、`ROUND_p78.md`

## E54（p79，PR33 BF16 Q 常驻分块保住 FP32 输出语义）

- 来源：`todo/p79/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 4，标准 P3（B4/S2048/C2048/topk512）。
- 候选：PR33 M256×N128×K128（8 行 query 共享 K、Q 常驻 L0A）改 BF16，
  接 p76 精确 FP32 整数排序键；保留 FP32 排名/分数、升序索引、尾部
  `-1`/`-inf`，visible ≤512 的行也实际打分。
- 精度：P3 两轮 pass，索引/值与独立 CPU 参考逐元素一致。
- 计时 p50：候选 403.08/402.79 µs vs base 445.01/444.88（−9.4%）；
  同环 CANN 402.83/403.09（CANN/ours 0.999/1.001）；p76 488.16/488.08。
- PMU task：候选 406.98、p76 510.68、base 458.46 µs；候选 MTE1
  41.62 µs（指令 351 vs 2706）、GM→L1 12352 vs 24005 KB、Cube 193.63 vs
  209.76；Fixpipe 249.52（62.3%）成为新瓶颈。
- 生成代码：ASC sha `052dc32b…d39b69e3`，与 README 一致；Q 的 L1→L0A
  在 K 循环外，循环内 BF16 MMAD 256×128×128。
- 结论：Q 常驻 + K 多行复用把搬运砍半，精确选择器未吃掉收益；候选在标准
  P3 上已与 CANN 持平。adapter 只覆盖标准 P3，按 README 暂不替换最优，
  动态长度与 P1–P8 留待后续。
- 证据：`runs/p79-develop/`、`ROUND_p79.md`

## E55（p80，八行复用接入 P2/P3 动态长度）

- 来源：`todo/p80/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 4/5/6/7。候选 `p80_live_qresident`：p79 BF16 M256×N128×K128 接入
  实时 `lengths`，保留八行共享 K、Q 常驻 L0A、精确 FP32 排名/分数、
  升序索引与 `-1`/`-inf`。
- 精度：P2/P3 动态边界 0/127/128/129/511/512/513/2047/2048、有符号、
  全零、近并列、原地更新全过；P1、P4–P8 全过。
- 计时 p50：P2 203.53/203.75 vs base 240.60/240.33（−15.3%），
  CANN/ours 1.081/1.080；P3 398.72/398.33 vs base 446.76/447.22
  （−10.8%），CANN/ours 1.010/1.010，比 p79 再快 0.74%/0.99%。
- P1/P4–P8 路径未改；正序 +2~4% 经反序复测确认为测量顺序偏差。
- PMU：P2 候选 task 203.59、MTE1 19.83、GM→L1 6211 KB、Fixpipe 111.53
  （55.7%）；P3 候选 task 403.01、MTE1 41.68、GM→L1 12357 KB、
  Fixpipe 231.60（58.0%）。Fixpipe 成为新瓶颈。
- 生成代码：P2 `9fc381ae…`、P3 `9a6dc48e…`，与 README 一致。
- 结论：八行复用 + Q 常驻在动态长度下仍成立，收益远超 live lengths 成本；
  **晋升为当前最优**。分发守卫 `(1,4096)`/`(4,2048)`、n=2048、topk=512，
  其余回退 `_split_batch`。
- 证据：`runs/p80-develop/`、`ROUND_p80.md`

## E56（p81，短 decode 调用开销与 PR33 decode 诊断）

- 来源：`todo/p81/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 4，基线 `p80_live_qresident`，PR33 `7fbf0b3`。
- 原接口（p59 脚本，20 次/样本）：
  - P4 public 18.07 → prepared 15.32 µs（−15.2%），CANN 16.48，
    CANN/ours 1.076；
  - P5 public 17.86 → prepared 14.33 µs（−19.8%），CANN 16.34，
    CANN/ours 1.140；
  - 正确性/输出所有权/live lengths 全过。前提是调用方复用输入存储。
- PR33 decode（10 次/样本，6 轮交错）：
  - P4（batch1，8 blocks）fp8_native 7.12、fp8_tile256 7.11、
    bf16_tile256 7.10 µs，启动开销主导；
  - P5（batch16，28 blocks）7.85 / 7.50 / 9.61 µs，BF16 慢 22.5%/28.2%；
  - 三版精度 pass（合法索引 + BF16 排名）。
- PMU：P5 BF16 MTE2 1.92→4.00 µs、Fixpipe 1.43→3.76 µs、
  GM→L1 132→264 KB；Cube 仅 10–11%，decode 由搬运/Fixpipe 主导。
- 结论：原接口差距主要来自调用绑定而非 kernel；PR33 融合单提交更快但
  接口语义不同（只返回索引、BF16 排名），本轮不晋升，最优仍为
  `p80_live_qresident`。
- 证据：`runs/p81-develop/`、`ROUND_p81.md`

## E57（p82，P4 BF16 单提交融合）

- 来源：`todo/p82/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 4/5/6，基线 `p80_live_qresident`。
- 候选 `p82_decode.py`：P4（1 行、2048 keys、top-512）单次 mixed launch
  完成 BF16 score + 精确 FP32 top-k；8 block × 256 keys，两路 AIV 写
  8 KiB workspace，跨核同步后 block0/AIV0 做有符号 FP32 radix 选择。
- ASC 检查通过：2 写/1 读/2 arrive/2 wait，顺序正确；SHA
  `d6fbe0c0…98bcba` 与 README 一致。
- 计时 p50：P4 public 19.98/20.08 → fused **14.87/14.91 µs**
  （−25.6%）；CANN 16.56/17.04，CANN/ours 1.114/1.143；
  p80_prepared 14.16/14.13（仍快约 5%）。
- 精度全过：独立参考、live lengths 0/1/63/64/65/511/512/513/2047/2048、
  有符号、全等分数、BF16 舍入碰撞、输出持有。
- 八例回归全过；非 P4 委托 p80，差异 <2%。
- 结论：单提交把 P4 两次 launch 合成一次，公开入口反超 CANN；prepared
  仍最快但需调用方复用输入。**晋升 P4 公共入口为 `p82_decode.py`**，
  其余形状仍 `p80_live_qresident`。
- 证据：`runs/p82-develop/`、`ROUND_p82.md`

## E58（p83，P5 单提交融合与 P3/P4 复测）

- 来源：`todo/p83/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 4/6/7。候选 `p83_decode.py`：P5 单次 mixed launch 完成 BF16 score +
  精确 FP32 top-k；128 个 N256 tile 分给 28 block，Q 同行驻 L0A，BF16 K
  单 64 KiB L0B 槽，两路 AIV 写 128 KiB 工作区，16 AIV 各读一行。
- ASC 检查通过，sha `6b7eed7e…c6a99b1` 与 README 一致。
- P5 计时 p50：p82 17.78/17.72 → p83 **14.55/14.49 µs**（−18.2%）；
  CANN 16.40/17.05（CANN/ours 1.128/1.177）；p80_prepared 14.19/14.11
  （仍快约 2.5%）。
- 精度全过：16 行不同长度、原地反转、负分数、全等分数、BF16 舍入碰撞、
  跨 batch 行隔离、输出持有。
- 八例回归全过；非 P5 委托 p82/p80。
- P3 复测：p83/p82 约 396.5 µs vs CANN 363.7/364.8 µs，差约 9%，
  两轮一致，下一轮优先追 P3。
- P4 复测：p83 委托 p82，约 14.8–15.0 µs，prepared 14.0–14.3，
  CANN 16.9–17.5；12.43 µs 异常未重现。
- 结论：单提交融合在 P5 同样反超 CANN；**晋升 P5 公共入口为
  `p83_decode.py`**，P4 仍 p82，其余 p80。
- 证据：`runs/p83-develop/`、`ROUND_p83.md`

## E59（p84，P3 约 32 µs 差距定位）

- 来源：`todo/p84/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 4，P3 标准因果输入，对照 p79（写死长度）与 p80（实时长度）。
- 计时 p50：p79 400.95/400.49、p80 397.09/396.58、CANN 362.65/364.17 µs。
  p80 比 p79 快约 1%，两版都落后 CANN 约 9%（CANN/ours 0.913/0.918）。
- **差距不在动态长度**：live lengths 只带来约 4 µs 差异且更快；
  p79→p80 的 Fixpipe 253→230 µs 可解释。
- PMU：Cube 两版几乎相同（193.6 vs CANN 195.5）；我们的 Fixpipe
  230–253 µs（58–63%），CANN 120.7 µs（29.6%），约 2 倍；我们的
  MTE1 41 µs、MTE2 202–211 µs、GM→L1 12.4 MB，均低于 CANN 的 137 µs、
  262 µs、26.1 MB。
- 计数口径：CANN profiler task 417.4 µs 高于其计时 363–364 µs，计数仅作
  结构线索，不能直接分解墙钟。
- ASC sha 与历史一致：p79 `052dc32b…`、p80 `9a6dc48e…`。
- 结论：差距集中在 score 交接/Fixpipe（L0C→UB），下一轮先做 score 交接
  的单项候选，减少字节或改布局，保持 FP32 排名与值。本轮不晋升。
- 证据：`runs/p84-develop/`、`ROUND_p84.md`

## E60（p85，P3 加宽 FP32 Fixpipe 与单槽对照）

- 来源：`todo/p85/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 4/5/7。候选 `n128_single`（N128、1 槽）与 `n256_single`（N256、
  1 槽），对照 p80（N128、2 槽）与 CANN。
- 精度全过：标准、实时长度原地更新、127/128/129、255/256/257、
  有符号/全零/近并列。
- 计时 p50：p80 396.83/395.72；n128_single 490.63/489.58（+23.6%）；
  n256_single 727.23/726.44（+83.5%）；CANN 397.43/403.38
  （CANN/ours 1.001/1.019）。
- PMU：N256 把 Fixpipe 233.24→136.52 µs、MTE2 220.28→180.79 µs，但
  task 725.7 µs；N128 单槽管道时间接近 p80 而 task +88 µs —— 损失是
  单槽串行化的停顿，Cube/Fixpipe 无法重叠。
- ASC sha 与 README 一致：n128 `ec6a32fb…`、n256 `9d6caa2c…`。
- 结论：单槽加宽不可行；压 Fixpipe 必须保留双缓冲，从交接字节数/布局
  入手。p84 的 CANN 362–364 µs 应是不同时钟状态，本轮 p80 与 CANN
  基本持平。本轮不晋升。
- 证据：`runs/p85-develop/`、`ROUND_p85.md`

## E61（p86，P3 FP32 UB 行距 144 对照）

- 来源：`todo/p86/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 4/6。候选 `n128_pitch144`：保留 p80 双槽与 M256×N128×K128，仅把
  FP32 UB 目的行距 128→144（512→576 B），AIV 按新行距读取。
- 精度全过：标准、原地更新、0/127/128/129、255/256/257、负分数、全零、
  FP32 近分。
- 计时 p50：候选 397.63/397.24 µs，p80 396.85/396.14（+0.20%/+0.28%）；
  CANN 363.12/365.72（CANN/ours 0.915/0.923）。
- PMU：Fixpipe 232.76→237.14 µs，task 403.79→404.08，MTE2/GM→L1 不变。
- ASC sha 与 README 一致：`a95f9dfc…`。
- 结论：FP32 UB 行距不是 Fixpipe 差距的成因，144 无收益。下一轮保留
  双槽，从减少 L0C→UB 字节或改交接方式入手。CANN 跨轮波动（363 vs
  397–403）需坚持同轮配对。本轮不晋升。
- 证据：`runs/p86-develop/`、`ROUND_p86.md`

## E62（p87，P3 阈值桶内 FP32 精排）

- 来源：`todo/p87/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 5。候选 `p87_bucket32`：前三轮 radix 找第 512 名所在高 14 位桶，
  压缩该桶后三轮低 18 位精排；score、N128、FP32 Fixpipe、双槽沿用 p80。
- 精度全过：标准、原地更新、有符号/全零/近并列/边界、CPU 桶参考
  （小桶/大桶/并列/补齐）、设备端大桶与跨桶选取。
- 计时 p50/p90：候选 384.32/384.64、383.98/384.61 µs；p80
  395.84/396.34、395.86/396.06（**−2.91%/−3.00%**）；CANN
  362.64/364.15、364.83/365.31（CANN/ours 0.944/0.950）。
- PMU：AIV Vec 290.17→266.31 µs，task 402.61→387.88；Fixpipe
  232.21→247.40 µs，Cube/MTE2/GM→L1 不变。
- ASC sha 与 README 一致：`5dfad67a…`；源码 sha `77f846d4…`。
- 结论：先分桶再精排能减少选择阶段向量工作量，但压缩/scatter 抬高
  Fixpipe，净收益仅约 3%，未同时领先 CANN，不晋升。当前最优不变。
- 证据：`runs/p87-develop/`、`ROUND_p87.md`

## E63（p88，P3 最后一轮直方图配额）

- 来源：`todo/p88/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 5/7。候选 `p88_hist_quota`：用最后一轮 radix 直方图的阈值 bin
  累计计数 `C` 直接算并列配额 `C - rank`，省掉阈值后数 `x > lo` 的
  整行扫描。
- 指导脚本修正：`bins` 的 `vci` 需 int32（`vcadd` 对 int16 加宽为
  int32）；配额 `C` 应取 `min{cum | cum > rank}`，不是
  `max{cum | cum <= rank}`。
- 精度全过：标准、原地更新、有符号/全零/近并列/边界、CPU 桶参考、
  设备端大桶与跨桶选取。
- 计时 p50：p88 375.06/374.38/374.51 µs；p87 384.06/383.62/383.97
  （**−2.34%/−2.41%/−2.46%**）；p80 396.01/396.24/395.74
  （−5.29%/−5.52%/−5.36%）；冷态 CANN 362.81/362.86/362.68
  （CANN/ours 0.969）。
- PMU：AIV Vec 266.22→258.49 µs，task 388.26→378.53；Fixpipe
  246.32→246.72，Cube/MTE2/GM→L1 不变。
- ASC sha：p87 `5dfad67a…`，p88 `6cde696c…`；源码 `d3d6cafa…`。
- 结论：直方图配额省掉一次整行扫描，方向有效，但仍落后冷态 CANN
  约 3.2%，不晋升。当前最优不变。
- 证据：`runs/p88-develop/`、`ROUND_p88.md`

## E64（p89，p88 接入八例回归并晋升）

- 来源：`todo/p89/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 5。完整入口把标准 P3 接到 p88 实卡修正版，P4/P5 走 p82/p83，
  其余走 p80；生成器与 `runs/p88-develop` 逐字节一致。
- 八例精度全过：P1–P8 correctness 均 pass；P3 动态长度、负分数、
  近分、并列、大桶、跨桶全过。
- 计时 p50：P3 current 396.35/395.74 µs，p88 375.50/374.36
  （**−5.26%/−5.40%**）；CANN 363.41/364.26。
- 非 P3：P1 +0.60%、P2 +0.06%、P4 +1.17%、P5 +1.82%、P6 +0.79%、
  P7 +0.88%、P8 +0.83%，绝对差 +0.1–0.35 µs；同一 baseline 跨轮
  波动 0.64 µs（P5 15.02↔15.66），不构成可复现回退。
- 合并入口 `p89_entry.py`（P3 分支并入 p83 dispatch）：P3 −5.21%，
  其余差值同量级，确认回退来自入口检查/测量波动。
- ASC sha：p88 `6cde696c…`；入口 `4b7307be…`。
- 结论：晋升 p88 为 P3 当前最优；P5 p83、P4 p82、其余 p80。
  CANN 冷态仍领先约 3%。
- 证据：`runs/p89-develop/`、`ROUND_p89.md`

## E65（p90，P3 两次 7 位粗分桶 + P7 诊断）

- 来源：`todo/p90/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 5/6/7。候选 `p90_radix7`：两次 7 位粗扫描代替 p88 的三次 6 位
  扫描，得到同一高 14 位阈值桶；桶内仍用原始 FP32 键三轮精排，保留
  直方图配额、索引升序、时变长度、FP32 score 与 Fixpipe 双槽。
- 精度全过：标准、原地更新、有符号/全零/近并列/边界、CPU 桶参考、
  设备端大桶/并列/跨桶。
- 计时 p50：p90 354.35/353.62 µs；p88 374.84/374.28
  （**−5.46%/−5.53%**）；p80 396.66/395.68（−10.66%/−10.63%）；
  冷态 CANN 362.53–362.66（CANN/ours 1.023–1.025，p90 首次胜出）。
- PMU：AIV task 374.74→355.80，AIV Vec 258.07→253.75，task
  378.40→360.12；Fixpipe 245.87→248.28、MTE2 213.83→219.00 略增。
- 八例：P1–P8 精度全过；P3 公开路径 396.86→354.79（−10.60%）；
  其余 +0.1–0.35 µs，在 baseline 跨轮噪声内。
- P7：public current 18.06/17.97、bound 17.96/17.78、CANN
  19.08/18.54；PR33 bf16_tile256 10.12 vs bf16_unsharded 13.26
  （分片 1.31×）；绑定比 CANN 快 4–6%，比 current 只快约 1%。
- ASC sha：p90 `90529253…`，与 README 一致。
- 结论：晋升 p90 为 P3 当前最优；P5 p83、P4 p82、其余 p80。
- 证据：`runs/p90-develop/`、`ROUND_p90.md`

## E66（p91，P6–P8 单提交精确分片 decode）

- 来源：`todo/p91/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 5。候选 `p91_long_sharded`：P6–P8 连续 BF16 长 decode 单次提交，
  28 个 mixed block 均分 128 个 N256 score tile，Q 驻 L0A、K 单 L0B
  槽 + 双 L1 槽；8 个 AIV 各对 4096 个连续 key 做精确 FP32 top-512，
  一个 AIV 对最多 4096 个候选精确归并。
- 精度全过：P6/P7/P8 标准、P7 动态长度 0/1/511/512/513/4095/4096/
  4097/28673/32767/32768、负分数、全零并列、输出持有均 pass。
- 计时 p50：P6 21.22/21.29、P7 21.18/21.39、P8 21.26/21.17 µs；
  current 18.64/18.60、18.72/18.71、18.59/18.62，三例两轮反序稳定
  慢 **13–16%**。CANN 18.33–18.53 µs，CANN/ours 约 0.86–0.88。
- ASC sha `0c0fed97…` 与 README 一致；Handoff 8/9 的 MTE3 写回、
  跨核到达、MTE2 等待、读回顺序均正确。
- 归因：8 路 FP32 分片选择加一次 4096 候选跨核归并，相对现有单次
  全局选择多出约 2.5 µs 固定开销；未出现“有收益但未达标”，不触发
  局部选择/归并占比测量。
- 结论：不晋升；P6–P8 继续沿用 p90 完整入口。当前最优 P3 p90_radix7、
  P5 p83、P4 p82、其余 p80。
- 证据：`runs/p91-develop/`、`ROUND_p91.md`

## E67（p92，长 decode 4×8-bit 精确选择）

- 来源：`todo/p92/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 5。候选 `p92_long_radix8`：在 p91 八分片拓扑下，把局部 top-k
  与归并改成四轮 8 位直方图（每轮 BIN0/BIN1 处理 256 桶），最后一轮
  直接算并列配额，去掉 p91 的整行严格大于阈值计数扫描；保留 32 位
  精确键、原始 FP32 值、动态长度、较小索引优先与升序输出。
- 4K 单独对照 p50：随机 6.074→5.296（−12.8%）、近分 6.018→5.049
  （−16.1%）、全零并列 5.968→4.709（−21.1%）；三组精度全过。
- P7 完整入口 p50：p92 21.04/21.11 µs，p91 20.78/21.08，current
  18.74/18.66，CANN 17.76/18.55。p92 相对 current 慢 12.3%/13.1%，
  相对 p91 仅 +1.2%/+0.2%。
- 结论：选择器变快被 score 阶段完全掩盖；关键路径在分片 score 与
  两道跨核交接（流量约 320 KiB）。ASC sha 整核 `cffed726…` 与 README
  一致，4K p91 `fc6d8a1c…`、p92 `d6970a0c…`。
- 不晋升，不跑 `--full`；P6–P8 继续沿用 p90 完整入口。当前最优 P3
  p90_radix7、P5 p83、P4 p82、其余 p80。
- 证据：`runs/p92-develop/`、`ROUND_p92.md`

## E68（p93，P7 分配开销与分片就绪）

- 来源：`todo/p93/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 5。诊断轮，无新候选。同一进程内配对 current_public/
  current_bound、p92_public/p92_reuse_work/p92_bound 与 CANN。
- 当前两提交 kernel 公开→预分配只省约 0.55 µs：18.04/18.13 →
  17.49/17.57（−3.0%/−3.1%）。
- p92 公开→复用工作区省约 2.4–2.5 µs：17.87/17.94 → 15.50/15.43
  （−13.2%/−14.0%）；再预分配输出只再省约 0.14 µs。
- 复用工作区后 p92 15.50/15.43 µs，比 current_public 快 14.1%/14.9%，
  比 CANN（18.02/18.57）快 16.2%/20.4%（CANN/ours 1.162/1.204）。
- PMU：当前两 kernel 9.00+11.42=20.42 µs，p92 单核 17.72 µs
  （−2.70）；AIV vec 10.04→8.36，MTE2 6.88→4.74，Fixpipe 0.54→4.19。
- 与 p92 轮的 21.04/21.11 差异归因于设备状态/同进程共存 kernel；
  本轮同一进程五路配对是开销拆分的可靠依据。
- 结论：不晋升；下一轮优先把“复用工作区”做成公开路径。当前最优
  P3 p90_radix7、P5 p83、P4 p82、其余 p80。
- 证据：`runs/p93-develop/`、`ROUND_p93.md`

## E69（p94，P6–P8 公开入口复用工作区）

- 来源：`todo/p94/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 5。候选 `p94_public`：公开入口按设备 + 当前 stream ID 缓存一块
  160 KiB 工作区（最多 32 组），每次调用仍接收本次 Q/K/weights/实时
  lengths 并返回独立输出；`p94_fresh_arena` 每次调用只分配一块。
- 复用确实省时间：P7 p94_public 19.57/19.01 µs，p92_public
  21.47/21.03（约 −2.0 至 −2.4 µs），与 p93 的 2.4–2.5 µs 一致。
- 但公开路径 Python 开销把它吃掉：p94_public 相对 current 在 P6
  +1.7%/+1.3%、P7 +2.3%/+1.8%、P8 −0.3%/+2.9%，三例都没有稳定提速。
- 与 p93 的 `p92_reuse_work` 15.50/15.43 相比，p94_public 多约
  3.5–4.0 µs，来自视图创建与 `current_device()`/
  `is_current_stream_capturing()`/`current_stream(device)` 查询。
- 单块 160 KiB arena 比多次分配慢 1.7–2.1 µs；保留多次分配布局。
- 精度全过：P7 动态长度、分片边界、负分数、并列、输出持有、同 stream
  连续调用、双 stream 独立工作区与独立输出全部 pass。ASC sha
  `cffed726…7440a` 与 p92 一致。
- 结论：不晋升、不跑 `--full`；下一轮把 stream 键与 capture 检查移出
  每次调用，保留复用工作区。当前最优 P3 p90_radix7、P5 p83、P4 p82、
  其余 p80。
- 证据：`runs/p94-develop/`、`ROUND_p94.md`

## E70（p95，P7 最终 4K 归并换 p90 桶选择）

- 来源：`todo/p95/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 5。候选 `p95_merge_bucket`：以 p92 为底，只把最终归并换成 p90
  精确选择（两次 7 位定位高 14 位阈值桶、压缩桶内键、低 18 位精排并
  取并列配额）；八个局部选择器仍走 p92 四轮字节 radix。
- 归并略快但整核收益在噪声内：预分配 p95_bound 15.01/14.94 vs
  p92_bound 15.04/14.97（−0.14%/−0.19%）；公开 p95_public
  20.65/20.44 vs p92_public 20.53/20.34（+0.56%/+0.50%）。
- 公开入口仍明显慢于当前：p95_public 相对 current 18.56/18.51 慢
  +11.2%/+10.4%；预分配 p95_bound 比 current 快 19.1%/19.3%，但被
  公开路径开销抵消（与 p93/p94 一致）。
- PMU：p92 task 18.13 → p95 17.91 µs（−0.22）；AIV0 17.41/vec 8.36
  → 17.24/8.06；其余分片 AIV 约 13.04→13.15、vec 约 5.0 不变。
- 精度全过（动态长度、分片边界、负分数、全等并列、跨分片 FP32 近分
  并列、padding、输出持有）。ASC sha `1168bd9b…` 与 README 一致。
- 结论：归并不是整核关键路径；不晋升、不跑 `--full`。下一轮优先压
  公开路径开销或采用 prepared 绑定。当前最优 P3 p90_radix7、P5 p83、
  P4 p82、其余 p80。
- 证据：`runs/p95-develop/`、`ROUND_p95.md`

## E71（p96，PR33 字节筛选 + 精确 FP32 精排）

- 来源：`todo/p96/README.md`；干净构建 `f31c019d`（`PYTHONPATH` dev root），
  设备 5。候选 `p96_pr33_exact`：从 p92 单提交融合核出发，同时替换
  八个局部选择和最终归并——原始 FP32 排序键取高 16 位，两轮字节累计
  直方图找阈值桶，压缩桶内键后用剩余位精排；保留 FP32 分数、相同分数
  按原索引保留配额。
- 预绑定 kernel 明显变快：p96_bound 13.30/13.04 µs，p92_bound
  14.99/15.04（−11.3%/−13.3%）；相对 current 19.10/18.54 快
  30.4%/29.7%；CANN/ours 1.338/1.421。
- 公开入口没有收益：p96_public 20.89/20.44，p92_public 20.81/20.47
  （+0.34%/−0.14%），相对 current 慢 +9.3%/+10.3%。
- 公开入口约 20 µs 已是 host-bound：bound→public 差约 7.6 µs（p92
  约 5.8 µs），kernel 省下的 1.7–2.0 µs 被分配/视图/提交开销完全掩盖。
  这也解释了 p94/p95 公开入口为何看不到 kernel 收益。
- PMU：p92 task 18.34 → p96 16.90 µs（−1.45）；AIV0 17.66/vec 8.40
  → 16.21/6.51；其余分片 AIV 13.30/vec 5.0 → 12.87/vec 3.9。
- 精度全过（动态长度、分片边界、带符号、全等并列、跨分片 FP32 近分、
  padding、输出持有）。ASC sha `f0c8b40a…` 与 README 一致。
- 结论：不晋升、不跑 `--full`；下一轮把 p96 接到低开销 prepared/
  绑定接口。当前最优 P3 p90_radix7、P5 p83、P4 p82、其余 p80。
- 证据：`runs/p96-develop/`、`ROUND_p96.md`

## E72（p97，交付入口 P1–P8 验收）

- 来源：`todo/p97/README.md`；交付验收轮，无新 kernel。入口
  `delivery/indexer_topk.py` 复用 p90/p83/p82/p80。干净构建
  `f31c019d`，CANN 9.2 `li920`。
- 八例精度全过；七份工作机 ASC 与 README 预验证一致（P1
  `d4c5a7b3`、P2 `9fc381ae`、P3 `90529253`、P4 `d6fbe0c0`、
  P5 `6b7eed7e`、长 decode score `4e32eea7`、top-k `d9528d48`）。
- 两轮反序 p50（交付/CANN）：P1 15.25/19.09、15.23/18.44；
  P2 201.65/216.45、201.76/216.71；P3 354.38/405.08、353.57/363.99；
  P4 15.65/12.08、15.84/16.54；P5 16.01/17.12、15.52/23.18；
  P6 18.94/18.35、18.81/18.17；P7 18.94/18.20、18.72/18.07；
  P8 18.67/18.01、18.61/18.06。
- 稳定领先（两轮 p50/p90 都更低）：P1、P2、P3；P3 冷态 CANN
  362.89 µs，CANN ÷ 交付 1.026。P5 两轮领先但 CANN 轮 b 离群；
  P4 两轮方向相反；P6–P8 仍由 CANN 领先（0.96–0.97×）。
- 运行中 `bench_spec.fp4_fake_quant` 在计时区外间歇报 `507035`；
  最终设备 5 逐例重试完成整轮，失败日志保留。
- 结论：交付入口在 P1/P2/P3 稳定领先 CANN；P6–P8 仍受公开路径
  host-bound 限制。当前最优不变。
- 证据：`runs/p97-develop/`、`ROUND_p97.md`、`DELIVERY.md`

## E73（PR #34 晋升，kernel-only 指标）

- 来源：用户决定最优算子按 PR #34；性能指标用 kernel-only
  `do_bench(backend="msprof")`。
- 交付入口改为 `delivery/pr34_indexer/`（tilelang 分支
  `84c4bab5`），`delivery/indexer_topk.py` 直接导出。
- 八例精度全过。卡 4，CANN 9.2 `li920`，TileLang `f31c019d`，
  单位 µs（ours/CANN）：P1 15.1/19.5、P2 204.9/242.9、
  P3 359.3/417.6、P4 7.0/11.1、P5 12.0/14.4、P6 8.8/18.1、
  P7 9.0/18.1、P8 9.0/18.2；CANN ÷ ours 1.16–2.05。
- 公开入口端到端约 26 µs，长 decode 两次提交导致 host-bound；
  该口径仅参考。
- 结论：PR #34 成为当前最优算子（全部 P1–P8）。
- 证据：`DELIVERY.md`、`delivery/pr34_indexer/`。
- MFU/BWU（kernel-only，Cube bf16 378 TFLOPS、HBM 1.6 TB/s，
  平衡点 236 FLOP/B）：P1 9.41%/22.25%、P2 44.36%/15.68%、
  P3 50.62%/18.06%、P4 0.63%/4.94%、P5 5.92%/46.09%、
  P6 8.07%/61.53%、P7 7.89%/60.16%、P8 7.89%/60.16%。
  P2/P3 计算受限（离 roofline 约 2 倍）；P6–P8 访存受限
  （约 1.6 倍）；P4/P1 小 shape 固定开销主导。
- **修正（2026-12-08）**：`do_bench(backend="msprof")` 对同名多 kernel
  只取 AIC 记录，PR #34 的 score/select 都叫 `main`，select 是
  AIV-only，被丢掉。`msprof op` 实测 P6 为 9.12 + 11.12 = 20.24 µs，
  CANN 单 kernel 18.2 µs。P6–P8 改为 CANN 领先（0.89–0.90×）；
  修正后 MFU 3.51%、BWU 26.75%。P1–P5 单 kernel 数字仍有效。
