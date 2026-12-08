# 状态

- 当前阶段：p67-develop 完成——AIC K offset 与 AIV lengths 预取均回退（P3 +15.7% / +6.4%），保留 p64 为最优
- 当前交付：`delivery/indexer_fwd_v41.py`（仍为 p37 = p36 + C1 + C3；未改交付）
- baseline 口径：`/home/w00933195/test.md` 的 P1–P8；ops-transformer 9.2.0 源码构建（li920，amortized）
- 交付性能（P1–P8 ours/baseline ratio，未变）：P1 0.70、P2 0.74、P3 0.63、P4 0.63、
  P5 0.64、P6 0.22（单次噪声，常态 ~0.85）、P7 0.87、P8 0.80
- 本轮结论（从 p40 B_fix 生成 5 个模块）：
  1. **`q_flat` 修复 P1 奇数行**：dense 独立参考 max_abs 4.6e-5，topk pass；
     P1 25.73 µs（CANN 21.48）。
  2. **`m_split_gm`**：Fixpipe `dual_dst=0b01`，每 AIV 读写自己的整行；
     P2 258.77 µs（−7.4% vs q_flat）、P3 518.17 µs（−6.4%），污染检查全过。
  3. **AIV 对屏障可移除**：nosync P2 256.45 / P3 514.10（−0.9% / −0.8%）。
  4. **`m_split_ub`**：每 AIV 在 UB 暂存 2 条完整行，去掉 GM 往返；
     P2 237.02 / P3 457.97 µs；对 gm −8.4% / −11.6%，对 q_flat −15.2% / −17.3%，
     对 CANN 1.087x / 1.166x。三者污染检查全过。
  5. **`scatter_indices`** 在 P4–P8 中性（−1.7%～+0.7%）。
  6. `p40/validate.py` 的 `mods["B_fix"]` 在 p41 变体集上 KeyError；
     用 `mods[names[0]]` shim 后继续（见 `ROUND_p41.md` §7）。
- 设备：主跑 `ASCEND_RT_VISIBLE_DEVICES=3`；M-split 扩展用 4。
- 下一步：`q_flat` 合入交付并重跑 P1–P8；`m_split_ub` 作为 P2/P3 融合路径候选，
  评估 UB 占用与更多 shape；decode 固定开销另开一轮。

## p42 追加

- 审计：`tl.manual_multi_buffer` 只有 `{k_l1.data: 2}`；AIC 有空 top-k 循环
  （每 slot 5 条 `asc_sync()`）；Fixpipe 等 AIV 返还槽位。
- 隔离 AIC 空循环的三种写法全部 lower 失败：`dup sid`（Vector 与 MixedKernel
  各建一个 sid）、cross-core sync 的 T.Task 校验、Cube 标量任务跨 UB+L1。
  显式帧要求 `TL_ENABLE_AUTO_SCHEDULE=False`，需手写全部跨核同步。
- 结论：空循环不是瓶颈（p40 offset A/B 中性）；剩余成本是 AIV 向量工作量。
  用 m_split_ub 对照 E14：P2 topk 仍暴露 70.1 µs（52%），P3 仍暴露 112.0 µs（43%）。
- 2 个 C→V 槽受 L0C 预算限制：2 累加器 x 2 版本 x 128 KiB = 512 KiB > 256 KiB；
  需先把结果 tile 缩到 64x256。
- 本轮无新候选；最优仍是 p41 `m_split_ub`：P2 237.02（1.087x）、P3 457.97（1.166x）。
- 下一步：直接压 AIV 向量工作量（topk 扫描 / score epilogue）。

## p42 比值口径说明

- 融合候选（p41/p42 变体集）：P1 1.20x、P2 1.09x、P3 1.17x、P4 3.18x、
  P5 2.93x、P6 1.47x、P7 0.99x、P8 1.08x。
- 交付模块（p37）：P1 0.70、P2 0.74、P3 0.63、P4 0.63、P5 0.64、
  P6 ~0.85、P7 0.87、P8 0.80。
- 两套口径不能混用：融合变体集的 P1/P4–P8 路径没有 p37 交付的 decode 快路径；
  P1 交付的 0.70 因奇数行 bug 不可信。统一口径需把 q_flat 合入交付并重跑 P1–P8。

## p43 追加

- `hybrid` = `q_flat`（修复交付 Q 搬运）+ P2/P3 走 p41 `m_split_ub`，其余六例走修复后交付。
- 精度：P1–P8 全过；P1–P3 dense 独立参考 max_abs 6.10e-5。
- 同轮性能比（CANN/hybrid，越大越好）：P1 0.82、P2 0.91、P3 0.88、P4 0.91、
  P5 1.00、P6 0.90、P7 0.95、P8 0.91。
- P4/P5 的 3x 是 p41 变体集缺 decode 快路径造成的假象，已排除。
- p42 的组件相减（topk 暴露 52%/43%）作废。
- 待办：msprof 设备区间并集与逐 kernel 映射尚未采集。

## p44 追加

- P1 恒等输出未落地：torch 版 46.53 µs（比 hybrid 25.98 慢 79%）；
  TileLang 恒等 kernel 撞 `ScalarDcacheBypass` 向量 store 与 SIMD_VF 禁 GM 访问；
  in-kernel 写索引还需 `sid` 感知的列分片。
- P4/P5 短 decode 融合不可行：P4 launch `argsSize 0`，P5 结果全错；
  `_fused_kernel` 假设 `rows_per_tile=qg*gpt` 且 `rows_per_batch>1`。
- P2/P3 保留 m_split_ub（237.62/459.81 µs）；P6–P8 保留长 decode 分片。
- 设备时间未采完：msprof 可运行但 MSTX 未绑定、首 launch 命中 Cast kernel、
  `--kernel-name=main_kernel` 未命中、10 launch 超时。
- 统一候选仍是 p43 hybrid；性能比 P1 0.82、P2 0.91、P3 0.88、P4 0.91、
  P5 1.00、P6 0.90、P7 0.95、P8 0.91。

## p45 追加

- 用原生 torch_npu.profiler（Level1 + PipeUtilization）采到 8 例候选与 8 例 CANN
  的设备区间并集与首尾 span；原始 trace 在 `/home/w00933195/p45-traces/`。
- 我们的调用固定 3 个 `main_kernel` launch；CANN 是 1 个 LightningIndexerV2（2 stream）。
- 设备 busy（µs，ours / CANN / 性能比）：P1 23.38/15.94/0.68、
  P2 234.0/213.5/0.91、P3 452.7/362.4/0.80、P4 5.70/9.77/1.72、
  P5 9.25/11.00/1.19、P6 17.39/16.84/0.97、P7 17.35/16.27/0.94、
  P8 17.13/15.74/0.92。
- P1 三个 kernel 15.86/15.88/7.49 µs，最后是 top-k；去掉它可回到 ~15.9，与 CANN 持平。
- P2 融合 kernel 的 AIC/AIV 各约 230.6 µs，已完全重叠。
- P4/P5 设备时间已优于 CANN，墙钟差来自 launch 间隔（span−busy 50.6/63.4 µs）。
- P6 的 top-k 单段 10.98 µs，是最大分段。
- 设备 3 本轮出现 507035，改用设备 4。

## p46 追加

- `compact_lengths`（长度广播 64→8 个 int32，32B 对齐）通过 P2/P3 独立精度：
  P2 237.28→236.13 µs（−0.49%）、P3 457.69→455.08 µs（−0.57%）。
- P3 融合 kernel msprof：`main_kernel, mix, 472.195 µs, 28 blocks, 56 mix blocks`；
  AIV Vec 65.6%、AIC Fixpipe 53.8%、Cube 49.9%、AIC MTE2 50.5%。
  AIV 向量是最忙段，top-k 未完全隐藏。
- P1 恒等输出仍未落地；方案为 p41 M-split 整行所有权 + lengths GM→UB +
  恒等 VF + UB→GM，物理宽度 256，需新写 P1 专用 kernel。
- P4–P8 沿用 p45 设备 busy：P4 5.70/9.77、P5 9.25/11.00、P6 17.39/16.84、
  P7 17.35/16.27、P8 17.13/15.74（ours/CANN）。

## p47 追加

- `p1_identity`（从 p41 M-split score 生成，固定物理 K=256，一次混合核写
  FP32 values + 升序 indices）P1 独立参考 pass。
- 设备 busy 15.38 µs（hybrid 23.38、CANN 15.94），kernel 本体已达标。
- 但整次调用 30.85 µs（hybrid 25.61）：多一次 BroadcastTo lengths 打包
  （2.62 µs）与 launch 间隔（span 168.14 µs）。
- 把 vis/packed 缓存到调用外：24.98 µs（性能比 0.889），略快于 hybrid。
- P2–P8 与 hybrid 同路径，精度全过；同轮性能比 0.85–0.96。
- 结论：正式采用 p1_identity 需把 lengths 打包移出算子调用。

## p48 追加

- `p1_live_lengths` 删除 host 侧 lengths 打包，每个 AIV 直接读自己的 int32。
- P1 p50 14.82 µs（CANN 23.57，性能比 1.59）；设备 busy 13.54、span 13.54，
  只剩 2 路 main_kernel（13.52/13.54），BroadcastTo 消失。
- 边界全过：sweep 0–256、相邻行不同、原地修改后重跑、两个独立 tensor。
- P1–P8（p1_live_lengths）性能比：P1 1.59、P2 0.912、P3 0.860、P4 0.906、
  P5 0.815、P6 0.920、P7 0.909、P8 0.976。P4/P5/P6 首轮为设备噪声，已复测。
- P3 的 InstrTimeline/分阶段采集本轮未做；p46 的 AIV Vec 65.6% 仍是主要依据。

## p49 追加

- `p48_control`（= p48 `p1_live_lengths`）P1–P8 独立精度全过，仍是当前最优版本。
- `p49_live_lengths` / `p49_mask_guard` 在 P2/P3 失败：`invalid index` 奇数行
  （P2 row=1063、P3 row=563；mask_guard P2 row=1066）；P1、P4–P8 通过。
- 根因：融合选择器的行所有权不是「每 AIV 一行」，`dual_copy(cl[row:row+qg])`
  的 2:1 切分把相邻两行分给两路 AIV，与选择器实际行基址不匹配。
- P1 三变体 14.43/14.49/14.51 µs（CANN 20.11，性能比 1.39–1.40）；
  P4–P8 三变体一致（P4 21.29–21.33、P5 23.49–23.59、P6 22.10–22.11、
  P7 21.72–21.90、P8 21.91–22.05）。
- P3 InstrTimeline 本轮未采（设备 507035）。

## p50 追加

- `p50_hist_register` P1–P8 精度全过，P2 237.21→230.67（−2.76%）、
  P3 456.73→440.10（−3.64%），为当前最优。
- `p50_packed_guard` P2/P3 精度通过，计时 236.47 vs control 237.14（−0.29%，
  噪声内）；P2/P3 边界全过。
- 4B lengths 失败与行映射无关：`f31c019d` 的 P3 ASC 中 `cl_pack` 用 `sid*64`、
  `out_idx/out_val` 用 `sid*512`，两路 AIV 处理相邻行，与 WSL `b1950fcb` 一致；
  问题在短搬运或同步。
- P3 InstrTimeline：`main_kernel, mix, 474.08 µs, 28 blocks, 56 mix`；
  VF 22.6%、WAIT_FLAG 10.3%、GET_BUF 9.1%、RLS_BUF 8.0%、SET_FLAG 7.7%、
  MMAD 5.1%；部分通道 1024 条/pipe 截断。
- 设备 trace：P4 busy 5.0/span 75.0、P5 9.0/74.0、P6 16.9/127.8、
  P8 16.5/91.8；长 decode topk 单段 10.6–10.7 µs。
- 本轮设备争用明显：P4 墙钟 34–48 µs（p49 21.3），CANN 也升至 19.96–30.75；
  P4 比值不可用，P6 首轮 42 µs 复测回到 23.9。

## p51 追加

- `p51_refine_fused` / `p51_refine_operands` P1–P8 与 P2/P3 边界全过。
- 两者都没有收益：P2 fused 241.51 vs 231.62（+4.27%）、operands 231.72 vs
  230.89（+0.36%）；P3 fused 462.37 vs 441.50（+4.72%）、operands 444.39 vs
  440.27（+0.94%）。P1/P7/P8 在噪声内。
- ASC 确认 `chistv2` 与 `vcmps_le` 同 VF，operands 扫描直接使用 `iv`；
  回退来自调度/寄存器压力，不是融合未生效。
- 设备 trace：P4 busy 5.28/span 78.64、P6 16.93/84.05 µs，topk 单段 10.81；
  融合核本体与 p50 一致。
- **保留 `p50_hist_register` 为当前最优。**

## p52 追加

- `p52_compact_tail` 精度全过：P1–P8、`tail_check`（并列 + 64 边界两侧）、
  P2/P3 边界（相邻长度、原地修改）。
- 性能中性：P2 231.88 vs 231.91（−0.01%）、P3 441.62 vs 440.87（+0.17%）；
  P1/P4–P8 均在噪声内。
- ASC 确认尾清零生效：P3 两路 AIV 与 P6 独立 top-k 均为
  `vcmp_ge(lanes, count)` 掩码 + 单次 `vsts_norm`，整块 `cap//64` 清零已删除。
- 设备 trace：P6 busy 17.04/span 117.65（topk 10.85）、P8 16.93/63.19
  （topk 10.78）µs，与 p50/p51 一致。
- **保留 `p50_hist_register` 为当前最优。**

## p53 追加

- 长 decode 分片 top-k 原型：P6/P7/P8 × 2/4/8 的 flat 与 sharded 精度全过，
  P6 ties fixture（并列 + 每片 513–521 候选）全过。
- 分片整体更慢：P6 32.87/33.84/58.41 vs flat 12.34；P7 42.62/37.75/47.67
  vs 12.37；P8 42.65/33.56/37.72 vs 12.32。
- 设备分段：P6 局部选择 7.03（flat 11.39），归并 3.35 + add 2.57 + cast 1.33
  + gather 1.91 = 16.18；P8 15.79 vs 11.46。局部并行收益被归并/索引恢复抵消。
- 控制组：P1 14.71、P2 230.41、P3 441.41、P4 28.45、P5 28.67、P6 22.27、
  P7 22.73、P8 22.67 µs；P4/P5 受设备争用。
- **长 decode 保留平面选择器；交付仍为 `p50_hist_register`。**

## p54 追加

- `p54_epilogue_unroll4` / `p54_epilogue_two_chains` P1–P8 与 P2/P3 边界全过。
- unroll4 回退：P2 268.67 vs 231.15（+16.2%）、P3 514.51 vs 440.46（+16.8%）。
- two_chains 中性：P2 231.30 vs 231.07（+0.10%）、P3 442.06 vs 440.77（+0.29%）。
- P3 PipeTimeline（p50 控制）：441.38 µs / 28 blocks / 56 mix；
  AIC cube 0.532、Fixpipe 0.561、MTE1 0.405、MTE2 0.474；
  AIV vec 0.682、scalar 0.103、MTE2 0.130、MTE3 0.075；
  AIC/AIV 平均活跃 426.2/429.9 µs，几乎完全重叠。
- `Source,PCSampling` 本轮为空（无 kernel 数据），阶段归因用 PipeTimeline。
- **保留 `p50_hist_register` 为当前最优。**

## p55 追加

- `p55_decode_lane_max` P1–P8 与 ties 精度全过。
- 性能中性：P5 23.79 vs 23.58（+0.86%）、P7 21.75 vs 21.79（−0.22%）；
  P1–P4/P6/P8 在噪声内。
- ASC 确认扫描内只有 `vmax(macc, x)`、循环后单次 `vcmax(macc)`；
  P7 的 512 次横向规约降为 1 次，但设备段未变。
- 设备 trace：P5 busy 9.29/span 90.40（score 6.11/6.09 + topk 3.18）；
  P7 busy 16.42/span 89.91（topk 10.27）。
- P5 的差距主要是 launch/host 间隔（span−busy ≈ 81 µs），不是 top-k 本体。
- **保留 `p50_hist_register` 为当前最优。**

## p56 追加

- `p56_p4_n128`（P4 score tile 256→128）精度全过：dense score 2048 列
  max_abs_error 3.05e-5；P1–P8 独立精度全过。
- P4 端到端中性：21.42 vs 21.39 µs（+0.15%），CANN 18.73，性能比 0.876。
- 设备 trace：候选 score 2.96/2.93 µs vs 对照 2.73/2.70；busy 5.8 vs 5.44。
  16 个 Cube block 的并行收益被更多 Q/weights 读取与固定开销抵消。
- **P4 保留 256 列 tile；不进入 64 列/28 核第二阶段。**

- P5 提交开销诊断：wrapped 23.31 µs vs prepared（预分配 + 两次直调）10.12 µs；
  设备段 9.73 vs 10.13 µs，差距全在 host 准备/提交。P5 的 0.798× 主要是
  可省开销，正式路径复用 workspace 后有接近 10.1 µs（约 1.86×）的潜力。

## p57 追加

- P4/P5 的 `wrapped` / `bound` / `reused` 三路径精度全过；P1–P8 控制组全过。
- 开销分层（µs，p50）：P4 21.57 → 12.83 → **7.47**；
  P5 22.99 → 12.99 → **10.00**。
- 设备核三条路径一致（P4 6.3–6.9、P5 10.0–10.5 µs），差异全在 host
  封装/分配/提交。
- 建议：优先 shape 专用绑定（`bound`）；调用方可持有 workspace 时用 `reused`。
- 交付仍为 `p50_hist_register`，本轮不改正式入口。

## p58 追加

- `p58_decode_fast`（P4/P5 shape 专用快速分派）P1–P8 精度全过；
  P4/P5 输出所有权与 lengths 原地更新全过。
- 正式入口提速：P4 22.07 → 19.94 µs（−9.7%）、P5 24.08 → 19.00 µs（−21.1%）；
  其余用例在噪声内。
- 设备调度不变：P4 两段约 6.2–7.1、P5 约 10.4–10.9 µs；
  CANN `LightningIndexerV2` 为 9.28/11.51 µs。
- 仍有 host 余量：p58 19.68/17.72，bound 12.53/12.60，reused 7.28/9.97 µs。
- 配对 CANN 比值：P4 0.846、P5 0.914；validate 的 P5 CANN 分母本轮偏低。
- **建议正式入口采用 shape 专用快速分派；其余 shape 仍用 p50 路径。**

## p59 追加

- `p59_prepared`（`prepare_short_decode` 显式复用输入绑定）P1–P8 精度全过；
  P4/P5 输出所有权与 lengths 原地更新全过。
- 显式绑定收益（同脚本配对）：P4 public 16.37 → prepared **13.99 µs**
  （CANN 16.20，比值 1.158）；P5 17.77 → **14.22 µs**（CANN 16.37，1.151）。
- 公开入口仍为 p58；validate 中 p59 与 p58 一致（噪声内）。
- 设备调度不变（score + 独立 top-k），只把视图/JIT 绑定移出调用。
- 适用条件：输入存储稳定、连续 bf16/fp32/int32、默认 mask/offset=0；
  替换存储/shape/布局需重新绑定。
- 本轮 CANN 分母波动大（P4 13.09、P5 23.67），交付判断用同脚本配对。

## p60 追加

- `p60_long_decode_fast`（P6–P8 公开入口绑定）P1–P8 精度全过；
  lengths 原地更新、旧输出保留、非连续 K 回退全过。
- 长 decode 提速：P6 22.62 → **19.31**（−14.6%）、P7 22.44 → **19.25**
  （−14.2%）、P8 22.36 → **19.39 µs**（−13.3%）；同轮比值 1.009/1.034/1.031，
  首次全部 ≥0.9×。
- 设备段不变：P6 score 6.09/6.07 + topk 10.63、busy 16.72；CANN 16.29 µs。
- P6 span 87.74 → 32.42 µs，收益主要来自提交间隔。
- P1–P5 回归正常；P4/P5 保留 p59 显式绑定。
- **P6–P8 采用 p60 快速分派；默认公开入口为 p60。**

## p61 追加

- `p61_group_max`（融合 score 组长度守卫提升）P1–P8 精度全过；
  P2/P3 的 initial、in_place_update 全过。
- 无收益：P3 439.85 → **442.02 µs（+0.49%）**、P2 230.65 → 231.19（+0.23%）；
  其余差异在噪声内。
- P3 设备主核 AIC/AIV 435.32 → 437.33 µs，AIC cycles +0.49%、AIV cycles +0.49%；
  守卫提升未减少活跃区间或等待。
- ASC 确认 `group_max` 已提到 K tile 循环外，循环内仅 `kt*512 < group_max`。
- **不晋升 p61；当前最优仍为 `p60_long_decode_fast`。**

## p62 追加

- `p62_compact_lengths`（每行 lengths 64→8 个 int32）P1–P8 精度全过；
  P2/P3 initial、in_place_update 全过。
- 无收益且更慢：P3 440.06 → **446.29 µs（+1.43%，三轮）**、P2 231.07 → 232.38
  （+0.57%，三轮）；其余在噪声内。
- P3 trace：BroadcastTo 3.84 → 3.64 µs，但主核 433.09 → 438.20 µs
  （+5.11），AIC/AIV cycles 各 +0.97%。
- ASC 确认每行 `cl_pack` 搬运 256B → 32B；更小搬运未缩短主核。
- **不晋升 p62；当前最优仍为 `p60_long_decode_fast`。**

## p63 追加

- `p63_no_hi_store` 与 `p63_refine_mul_scale` P1–P8 精度全过；
  P2/P3 initial、in_place_update 全过；near-ties（n=2048/32768）三版全过。
- 两候选都回退：no_hi P3 440.29 → **456.46 µs（+3.67%，三轮）**、
  P2 230.51 → 237.88（+3.20%）；mul P3 440.14 → **452.82 µs（+2.88%，三轮）**、
  P2 231.21 → 238.65（+3.22%）。
- P3 trace：主核 434.38/434.41 → 451.39/451.42（no_hi）、447.06/447.09（mul）；
  AIC cycles 19.27M → 20.15M / 19.94M。
- ASC 确认改写生效：no_hi 不再生成上界 UB store；mul 为 `vmuls(iv,127)`。
- P6–P8 的 mul 候选无稳定收益。**不晋升；当前最优仍为 `p60_long_decode_fast`。**
- p60 对照本轮 P3 约 0.899–0.901×，基本贴在 0.9× 门槛。

## p64 追加

- `p64_pair_wave_reverse`（仅 P3 融合核的奇偶波往返 pair 分配）P1–P8 精度全过；
  P3 initial、in_place_update 全过。
- P3 三轮稳定提速：439.12→433.77、440.46→434.61、439.73→434.51 µs；
  均值 439.77 → **434.29（−1.25%）**。
- 同轮 CANN 395.71/395.48/394.96 µs，候选比值 **0.912/0.910/0.909**；
  p60 对照同轮 0.901/0.898/0.898，首次稳定越过 0.9×。
- P3 trace：主核 433.80/433.82 → 430.64/430.66 µs；AIC cycles 19.283M → 19.255M。
- 其余入口噪声内（P2 −0.10%、P1 +0.22%、P4 +0.64%、P5 +0.54%、
  P6 +0.36%、P7 −0.76%、P8 −0.19%）。
- **晋升 `p64_pair_wave_reverse` 为当前最优；其他 shape 与 p60 一致。**

## p65 追加

- 诊断轮，无新算子；p64 仍为当前最优。
- p64 收益来自尾部均衡：AIC 每块 max 437.68→435.23、median 427.90→423.67；
  AIV max 441.26→438.80、median 431.53→427.31。
- 各 pipe 中位数基本不变（cube 228→223、fixpipe 242→237、vec 293→289），
  不是 K 复用或流水缩短。
- 与 CANN 差距不在尾部：CANN AIC 块间跨度约 107 µs，我们约 25 µs；
  差距在每块 pipe 工作量，主要是 AIC fixpipe（约 2× CANN）和 AIV vec（+32%）。
- 八例回归正常：P3 440.68→435.17（−1.25%，0.910）、第二轮 439.41→434.06（0.910）。
- 采集限制：p60 设备 4 全量；p64 设备 4 仅 PipeTimeline（组合指标两次 507035）；
  CANN 设备 5（`*LightningIndexer*`）。

## p66 追加

- `p66_gemm_pair_early` 与 `p66_fixpipe_pair_early` P1–P8 精度全过；
  P2/P3 initial、in_place_update 全过。
- 两候选都中性：gemm P3 435.89→436.51（+0.14%），复测 +0.14%/+0.11%；
  fixpipe P3 434.81→434.85（+0.01%），复测 −0.01%；P2 均持平。
- ASC：p64 对照已是先两条 GEMM、再两条 Fixpipe；Fixpipe 提前版只移动一条
  `asc_sync_wait`，GEMM 提前版交换两组角色与同步顺序，未产生新重叠。
- P3 trace：主核 428.76/428.79 → 429.68/429.70 µs（gemm，+0.21%）；
  AIC cycles 19.228M → 19.311M；CANN 361.17/361.20 µs。
- Fixpipe 提前版两次 trace 均 507035，未取得；按 ASC 判定为同一调度。
- **不晋升；当前最优仍为 `p64_pair_wave_reverse`。**

## p67 追加

- `p67_k_offset` 与 `p67_lengths_prefetch` P1–P8 精度全过；
  P2/P3 initial、in_place_update 全过。
- 两候选都回退：k_offset P3 434.43→**502.74（+15.7%）**、P2 +16.4%；
  lengths P3 434.69→**462.61（+6.4%）**、P2 +5.2%。
- P3 trace：主核 427.26/427.28 → 496.82/496.85（k_offset）、
  457.08/457.11（lengths）；AIC cycles 19.19M → 22.00M / 20.42M。
- ASC：k_offset 已生成 `kt&1` 槽与 `(kt+1)&1` 消费；lengths 两条 256B 搬运
  已前移，但 ASC 从 34.8KB 涨到 53.2KB（+53%）。
- **预取未兑现重叠；不晋升，当前最优仍为 `p64_pair_wave_reverse`。**

## p67 P5 正对照

- `msprof op simulator`（Ascend950PR_9589）跑 p64 的 P5，score 覆盖 28 AIC + 56 AIV。
- AIC 中位 MTE2 8.79、CUBE 9.06，MTE2∩CUBE 8.77（约 99.8% 被掩盖）；
  AIV 中位 MTE2 9.31、VECTOR 5.02，MTE2∩VECTOR 4.72（约 50.7%）。
- P3 设备数据：AIC MTE2 201.6 vs cube 228.4（88%），AIV 55.7 vs vec 293.0（19%）。
- 结论：AIC MTE2 有可重叠空间；p67_k_offset 的 +15.7% 来自 offset 流水新增开销。

## p68 追加

- `p68_producer_first` P1–P8 精度全过；P2/P3 initial、in_place_update 全过。
- 仍回退：P3 435.38→**478.05（+9.8%）**，复测 434.22→476.90、434.56→476.55；
  P2 230.58→**252.04（+9.3%）**；其余 ±0.8% 内。
- ASC：新 K 的 `asc_copy_gm2l1_nd2nz` 已位于旧 K 两次 GEMM 之间，
  但前面仍有 `asc_sync_pipe(PIPE_MTE2)` 与 MTE1 返槽等待；
  文件 34813→36635 B（+5.2%）。
- lowering 报 `M->MTE2` / `MTE2->M` 跨迭代 flag 环 malformed（p64 无）。
- **不晋升，当前最优仍为 `p64_pair_wave_reverse`。**

## p69 追加

- 三变体 P1–P8 精度全过；P3 edge initial/in_place_update 全过。
- `p69_n256`（P3 K tile 512→256）稳定改善：
  435.33→**424.70（−2.44%）**、433.62→**422.88（−2.48%）**、
  434.42→423.51（−2.51%）；性能比 0.916–0.918 → **0.939–0.942**。
- `p69_n256_l0`（显式 L0B 早返）回退 **+9.8%**：477.86 / 475.94 / 476.77。
- ASC：n256 为 2 个 32768-bf16 K L1 槽，返槽仍在两次 256-GEMM 后；
  l0 在 `asc_copy_l12l0b` 后、首条 `asc_mmad` 前返槽，但 L0B 单槽串行。
- **晋升 `p69_n256` 为当前最优；`p69_n256_l0` 不晋升。**

## p70 追加

- 三候选 P1–P8 与 edge 全过。
- `p70_p2_n256`（P2 迁移 N=256）稳定改善 P2：
  230.94→**220.07（−4.71%）**、230.82→**219.32（−4.98%）**；
  CANN 217.33/217.44；性能比 **0.987–0.991**。P3 与 p69_n256 相同。
- `p70_p3_stage3`（P3 num_stages 3）小幅改善 P3：
  424.93→**421.49（−0.81%）**、423.00→**419.63（−0.80%）**。
- `p70_p3_n128` 回退 **+48.9%/+49.2%**（632.54/630.95）。
- 合并 stage3 + P2 N256：P3 −0.95~1.00%、P2 −4.99~5.16%，
  但 P1 14.8→**25.0 µs**（设备 5/6/7 三次复现），原因未定位，不交付。
- **晋升 `p70_p2_n256` 为当前最优；stage3 单独保留待合并问题定位。**

## p71 追加

- p70 的 P1 回退是 `validate.py` 的 P1 输入选择差异：合并名未登记，
  P1 收到补齐到 512 的 key，走了不同 dispatch；p71 已登记。
- 复测两版都进 P1 专用入口，配对持平：
  14.58/14.62（顺序 A）、14.49/14.71（顺序 B）。
- P2 收益保留：218.67/218.60、218.87/218.97；CANN 217.70；比值 0.994。
- P3 干净复测 424.88→**421.42（−0.81%）**；CANN 396.01；比值 0.940。
- P4–P8 无回退；P2/P3 edge 全过。
- **晋升 `p70_p2_n256_stage3` 为当前最优。**

## p72 追加

- 只采普通 PMU（Memory,PipeUtilization,L2Cache），设备 4，1650 MHz；
  对照 p71 的 `p70_p2_n256_stage3`。
- P3 GM→L1 671,223,296 B = 640 MiB，与静态 payload（Q 64 + K 576 MiB）一致。
- P3 AIC MTE2 忙时中位 202.06 µs / 核时长 405.2 µs = **49.1%**；
  28 核忙时 196.1–206.4 µs，均匀，无尾部失衡。
- P3 每核活跃带宽 **119.2 GB/s**（工具 111.0），高于同设备 `copy-hot`
  的 101.3 GB/s（工具 94.4）；任务级 1584 GB/s vs 2692 GB/s。
- `copy-hot` MTE2 占 97.1%、L2 100%；P3 占 49.1%、L2 89.9%。
- P2 同型：320 MiB、47.7%、121.6 GB/s、L2 89.9%；P1 81.1 GB/s、P5 66.6 GB/s。
- 历史：p64 N512 704 MiB/202.1 µs/130.3 GB/s；CANN 608.68 MiB/203.9 µs
  （63.4%）/108.1 GB/s/任务 1530 GB/s。
- **结论：P3 不是带宽饥饿，差距在 MTE2 覆盖（空泡）；下一步减少空泡，
  不加宽 tile、不追带宽。**

## p73 追加

- 两候选 P1–P8 与 P3/P2 edge 全过。
- `p73_visible_loop`（可见长度驱动循环）中性：P3 419.59→419.56（−0.01%），
  复测 420.23→419.81（−0.10%）；P2 218.96→220.86（+0.87%），
  复测 218.58→220.79（+1.01%）。
- `p73_visible_offset`（动态循环 + enable_offset）回退：P3 +0.58%/+0.55%；
  P2 **+18.9%/+19.3%**（260.39/260.72）。
- ASC：loop 为 `kt < visible_tiles`；offset 为 `kt < visible_tiles+2`，
  先发 K[kt] DMA、再算 K[kt−1] 一路 GEMM；lowering 报 `k_l1`/`acc`/`lg`
  non-affine 版本计算告警。
- **两候选都不晋升，当前最优仍为 `p70_p2_n256_stage3`。**

## p74 追加

- 用干净重建的 TileLang `f31c019d`（dev root，`libtilelang.so` sha `4efe0a63…`），
  设备 4，对照 p71 的 `p70_p2_n256_stage3`。
- 生成代码与旧工作机库不同：P3 K L1 由 `&1`（2 槽）变为 **`%3`（3 槽）**；
  AIV SIMD VF 分支复制成 AIV0/AIV1 两套（`simd_vf` 28→56）；
  P3 ASC 34797→76012 B、P2 ASC 32682→71820 B。
- 新构建整体变慢：P3 445.84/446.92 vs 旧 421.42（+5.8%/+6.1%）；
  P2 240.13 vs 218.9（+9.7%）；P1 16.64 vs 14.49；P4–P8 +2~6%。
- 新构建下 stage3 仍优于 stage2：467.30/466.91 vs 449.41/448.19（约 −4%）。
- PMU：新构建 P3 task 461.01 µs、MTE2 224.04（49.9%）、活跃 108.0 GB/s
  （旧 119.2）、任务 1456 GB/s（旧 1584）；流量仍 640 MiB、L2 89.8%。
- 精度全过（P1–P8、P2/P3 edge）。
- **当前最优仍为 `p70_p2_n256_stage3`；新构建下性能比改为 P3 约 0.889、
  P2 约 0.907（同环 paired-CANN）。**

## p75 追加

- 干净构建 `f31c019d`（dev root，`libtilelang.so` sha `4efe0a63…`），设备 4，
  对照 `p70_p2_n256_stage3`，候选 `p75_vmula`（`vadd(vmuls)` → `vmula`，
  每 head 广播权重）。
- P3 两轮回退：484.29/481.84 vs 447.51/448.07 µs（**+8.2%/+7.5%**）；
  顺序对调后结论一致。同环 CANN 375.59/372.47。
- 精度 P3 两轮 pass；未跑 `--full`（无收益，门槛未达）。
- 生成代码：P3 ASC 76012→76116 B（+104 B），`vmula` 4 处，diff 仅归约改写
  与每 `j` 一条 `vdup`；ASC sha `3770292…3a322d` 与 README 一致。
- 全负 score 探针复现既有越界失败（选出 ≥1024 索引），与 p75 无关。
- **候选不晋升，当前最优仍为 `p70_p2_n256_stage3`；性能比 P3 约 0.889、
  P2 约 0.907（同环 paired-CANN）。**

## p76 追加

- 干净构建 `f31c019d`（dev root，`libtilelang.so` sha `4efe0a63…`），设备 4，
  对照 `p70_p2_n256_stage3`，候选 `p76_exact_radix`（FP32→单调 `uint32` 键，
  六轮整数 histogram 找第 512 名）。
- **有符号正确性修复成立**：P2/P3 全负、混合、全零、近并列、变长行均与精确
  Torch 秩一致；索引在 `[0,visible)`、严格递增、值逐位相等、padding `-1`/`-inf`。
- **性能回退**：P3 490.78/488.28 vs 447.20/448.72 µs（**+9.7%/+8.8%**）；
  同环 CANN 372.29/372.52。两轮顺序对调结论一致。
- 精度 P3 两轮 validate pass；未跑 `--full`（无收益）。
- ASC sha 与 README 一致：P2 `53b8622…d65e1b3`、P3 `0fb445f…ebfe38e`；
  均含六轮整数键 histogram。
- **候选不晋升，当前最优仍为 `p70_p2_n256_stage3`；性能比 P3 约 0.889、
  P2 约 0.907（同环 paired-CANN）。有符号正确性方案保留为比较依据。**

## p77 追加

- 干净构建 `f31c019d`（dev root，`libtilelang.so` sha `4efe0a63…`），设备 4，
  对照 `p70_p2_n256_stage3`，候选 `p77_signed_fallback`（普通行沿用原选择器，
  含负权重或行最大值 ≤0 的行走 p76 精确排序键 selector）。
- **正确性保留**：P2/P3 全负、混合、全零、近并列、变长行均与精确 Torch 秩
  一致；P3 两轮 validate pass。
- **性能仍回退**：P3 470.84/469.09 vs 447.41/448.16 µs（**+5.2%/+4.7%**）；
  同环 CANN 372.64/375.29。两轮顺序对调结论一致。
- 未跑 `--full`（未达持平门槛）。ASC sha 与 README 一致：
  P2 `8c8fe50…ec1a`、P3 `9b98c3c…19f8`；含 `vcmin` 权重检查、按行分支与精确 histogram。
- **候选不晋升，当前最优仍为 `p70_p2_n256_stage3`；性能比 P3 约 0.889、
  P2 约 0.907（同环 paired-CANN）。按行分流的有符号修复保留为正确性方案。**

## p78 追加

- 干净构建 `f31c019d`（dev root），设备 4，PR33 `7fbf0b3` 同分块
  （M256×N128×K128，B4/S2048/C2048/topk512）诊断：原生 FP8 vs 仅改 Q/K
  存储类型的 BF16。
- 精度：两版抽样均 pass（短前缀、跨 512 边界、长行，索引合法唯一、
  分数集合与 BF16 排名精确一致）。
- 计时（交错 6 轮 × 10 次/样本，p50）：FP8 145.25 µs、BF16 197.80 µs，
  **FP8 快 1.36×**（p90 149.47 / 198.47）。
- PMU task：FP8 148.49 µs、BF16 204.08 µs；Cube 90.61 vs 181.22（2.0×），
  Fixpipe 128.08 vs 199.56（FP8 下占 88.7%），MTE2 138.33/190.44，
  GM→L1 5568/11136 KB。
- ASC sha 与 README 一致：FP8 `c97f6a0c…`、BF16 `01e5b345…`；MMAD 分别为
  `fp8_e4_t` / `bfloat16_t`。
- **本轮为诊断，不晋升**；PR33 只返回索引、按 BF16 排名，与我们的 FP32
  分数输出接口不同。当前最优仍为 `p70_p2_n256_stage3`，新构建下
  P3 约 0.889、P2 约 0.907。

## p79 追加

- 干净构建 `f31c019d`（dev root），设备 4，标准 P3（B4/S2048/C2048/topk512）。
  候选 `p79_bf16_qresident`：PR33 的 M256×N128×K128（8 行共享 K、Q 常驻
  L0A）改 BF16，接 p76 精确 FP32 整数排序键，保留 FP32 排名/分数、升序索引、
  尾部 `-1`/`-inf`。
- **精度两轮全过**：索引/值与独立 CPU 参考逐元素一致，visible ≤512 行也打分。
- **P3 提速 9.4%**：候选 403.08/402.79 µs vs `p70_p2_n256_stage3`
  445.01/444.88（−9.42%/−9.46%）；同环 CANN 402.83/403.09，CANN/ours
  **0.999/1.001**；p76 对照 488.16/488.08（候选快 17.4%）。
- PMU task：候选 406.98、p76 510.68、base 458.46 µs；候选 MTE1 41.62 µs
  （指令 351，base 184.25/2706）、GM→L1 12352 KB（base 24005）、Cube
  193.63（base 209.76）；Fixpipe 249.52（62.3%）成为新瓶颈。
- ASC sha 与 README 一致：`052dc32b…d39b69e3`；Q 的 L1→L0A 在 K 循环外，
  循环内 BF16 MMAD 256×128×128。
- **候选暂不替换当前最优**（adapter 只覆盖标准 P3；动态长度与 P1–P8 待做）。
  当前最优仍为 `p70_p2_n256_stage3`，新构建下 P3≈0.889、P2≈0.907；
  p79 候选在标准 P3 上已与 CANN 持平。

## p80 追加

- 干净构建 `f31c019d`（dev root），设备 4/5/6/7。候选 `p80_live_qresident`：
  p79 的 BF16 M256×N128×K128 接入实时 `lengths`，保留八行共享 K、Q 常驻
  L0A、精确 FP32 排名/分数、升序索引与 `-1`/`-inf`。
- **精度全过**：P2/P3 动态边界 0/127/128/129/511/512/513/2047/2048、
  有符号/全零/近并列/原地更新；P1、P4–P8 全部 pass。
- **P2 提速 15.3%**：203.53/203.75 vs 240.60/240.33 µs；同环 CANN
  219.97/220.10，CANN/ours **1.081/1.080**。
- **P3 提速 10.8%**：398.72/398.33 vs 446.76/447.22 µs；同环 CANN
  402.53/402.28，CANN/ours **1.010/1.010**；比 p79 再快 0.74%/0.99%。
- P1/P4–P8 路径未改，正序 +2~4% 经反序复测确认为测量顺序偏差。
- PMU：P2 候选 task 203.59（MTE1 19.83、GM→L1 6211 KB、Fixpipe 111.53）；
  P3 候选 task 403.01（MTE1 41.68、GM→L1 12357 KB、Fixpipe 231.60，
  占 58.0%）。Fixpipe 成为新瓶颈。
- ASC sha 与 README 一致：P2 `9fc381ae…`、P3 `9a6dc48e…`。
- **晋升：当前最优改为 `p80_live_qresident`**
  （`runs/p80-develop/sources/p80_live_qresident.py`）。分发守卫：
  `(1,4096)`/`(4,2048)`、n=2048、topk=512、`apply_mask`、`offset=0`；
  其余形状回退 `_split_batch`。

## p81 追加

- 干净构建 `f31c019d`（dev root），设备 4，基线 `p80_live_qresident`，
  PR33 `7fbf0b3`。本轮为短 decode 与 PR33 迁移诊断。
- **原接口 prepared 绑定收益显著**：P4 18.07→15.32 µs（−15.2%），
  CANN 16.48，CANN/ours 1.076；P5 17.86→14.33 µs（−19.8%），
  CANN 16.34，CANN/ours 1.140；正确性/输出所有权/live lengths 全过。
  前提是调用方复用同一组输入存储。
- **PR33 decode**：P4（batch1，8 blocks）三版均约 7.1 µs，启动开销主导；
  P5（batch16，28 blocks）fp8_native 7.85、fp8_tile256 7.50、
  bf16_tile256 9.61 µs（BF16 慢 22.5%/28.2%）。三版精度 pass。
- PMU：P5 BF16 MTE2 1.92→4.00、Fixpipe 1.43→3.76 µs、GM→L1 132→264 KB；
  Cube 仅占 10–11%，decode 由搬运/Fixpipe 主导。
- **不晋升**：PR33 只返回索引、按 BF16 排名，与 p80 的 FP32 分数接口不同。
  当前最优仍为 `p80_live_qresident`。

## p82 追加

- 干净构建 `f31c019d`（dev root），设备 4/5/6，基线 `p80_live_qresident`。
  候选 `p82_decode.py`：P4 单次 mixed launch 完成 BF16 score + 精确 FP32
  top-k，8 block × 256 keys，两路 AIV 写 8 KiB workspace，跨核同步后由
  block0/AIV0 做有符号 FP32 radix 选择。
- ASC 检查通过，SHA256 `d6fbe0c0…98bcba` 与 README 一致。
- **P4 public 提速 25.6%**：19.98/20.08 → **14.87/14.91 µs**；同环 CANN
  16.56/17.04，CANN/ours **1.114/1.143**。
- **仍慢于 prepared 约 5%**：p80_prepared 14.16/14.13 µs；若调用方可复用
  输入存储，prepared 仍是 P4 最快路径。
- 精度全过：独立参考、live lengths 0/1/63/64/65/511/512/513/2047/2048、
  有符号、全等分数、BF16 舍入碰撞、输出持有。
- 八例回归全过：P1–P8 correctness 均 pass；非 P4 委托 p80，差异 <2%。
- **晋升：P4 公共入口改用 `p82_decode.py`**
  （`runs/p82-develop/sources/p82_decode.py`，依赖
  `runs/p80-develop/sources/p80_live_qresident.py`）；其余形状仍走
  `p80_live_qresident`。

## p83 追加

- 干净构建 `f31c019d`（dev root），设备 4/6/7。候选 `p83_decode.py`：
  P5（16 行、2048 keys、top-512）单次 mixed launch 完成 BF16 score +
  精确 FP32 top-k；128 个 N256 tile 连续分给 28 block，Q 同行驻 L0A，
  BF16 K 单 64 KiB L0B 槽，两路 AIV 写 128 KiB 工作区，16 AIV 各读一行。
- ASC 检查通过，SHA256 `6b7eed7e…c6a99b1` 与 README 一致。
- **P5 public 提速 18.2%**：17.78/17.72 → **14.55/14.49 µs**；同环 CANN
  16.40/17.05，CANN/ours **1.128/1.177**；p80_prepared 14.19/14.11
  （仍快约 2.5%）。
- 精度全过：独立参考、16 行不同长度、原地反转、负分数、全等分数、
  BF16 舍入碰撞、跨 batch 行隔离、输出持有。
- 八例回归全过：P1–P8 correctness 均 pass；非 P5 委托 p82/p80。
- **P3 复测仍差约 9%**：p83/p82 约 396.5 µs，CANN 363.7/364.8 µs，
  两轮一致，下一轮优先追 P3。
- **P4 复测稳定**：p83 委托 p82，约 14.8–15.0 µs，prepared 14.0–14.3，
  CANN 16.9–17.5；12.43 µs 的 CANN 异常未重现。
- **晋升：P5 公共入口 = `p83_decode.py`**
  （`runs/p83-develop/sources/p83_decode.py`，依赖 p82/p80）；P4 仍
  `p82_decode.py`，其余形状仍 `p80_live_qresident`。

## p84 追加

- 干净构建 `f31c019d`（dev root），设备 4，P3 标准因果输入，对照 p79
  （写死长度）与 p80（实时长度）。
- **p79 并不更接近 CANN**：p79 400.95/400.49 µs，p80 397.09/396.58 µs，
  p80 反而快约 1%；两版都落后 CANN 362.65/364.17 约 9%
  （CANN/ours 0.913/0.918）。
- **差距不在动态长度**：live lengths 只带来约 4 µs 差异且更快；
  p79→p80 的 Fixpipe 253→230 µs 可解释。
- **结构差异集中在 Fixpipe**：Cube 两版几乎相同（193.6 vs CANN 195.5）；
  我们的 Fixpipe 230–253 µs（58–63%），CANN 120.7 µs（29.6%），约 2 倍。
  我们的 MTE1 41 µs、MTE2 202–211 µs、GM→L1 12.4 MB，均低于 CANN 的
  137 µs、262 µs、26.1 MB。
- 计数口径：CANN profiler task 417.4 µs 高于其计时 363–364 µs，计数仅作
  结构线索。
- ASC sha 与历史一致：p79 `052dc32b…`、p80 `9a6dc48e…`。
- **下一轮方向**：先做 score 交接的单项候选，减少 L0C→UB/Fixpipe 字节或
  改交接布局，保持 FP32 排名与值。本轮不晋升。

## p85 追加

- 干净构建 `f31c019d`（dev root），设备 4/5/7，P3 标准因果输入。候选
  `n128_single`（N128、1 槽）与 `n256_single`（N256、1 槽），对照 p80
  （N128、2 槽）与 CANN。
- **精度全过**：标准、实时长度原地更新、127/128/129、255/256/257、
  有符号/全零/近并列。
- **单槽代价远大于 Fixpipe 收益**：n128_single 490.63/489.58 µs
  （比 p80 **+23.6%/+23.7%**）；n256_single 727.23/726.44 µs
  （**+83.3%/+83.6%**）。
- PMU：N256 把 Fixpipe 233.24→136.52 µs、MTE2 220.28→180.79 µs，但
  task 725.7 µs；N128 单槽管道时间接近 p80 而 task +88 µs，说明损失是
  单槽串行化的停顿，Cube/Fixpipe 无法重叠。
- **本轮 CANN 397.43/403.38 µs**，p80 396.83/395.72，CANN/ours
  1.001/1.019，基本持平；p84 的 CANN 362–364 µs 应是不同时钟状态，
  P3 的“9% 差距”不是稳定量。
- ASC sha 与 README 一致：n128 `ec6a32fb…`、n256 `9d6caa2c…`。
- **不晋升**：下一轮应在保留双槽的前提下减少 L0C→UB 字节或改交接布局，
  不再走单槽加宽。

## p86 追加

- 干净构建 `f31c019d`（dev root），设备 4/6，P3 标准因果输入。候选
  `n128_pitch144`：保留 p80 双槽与 M256×N128×K128，仅把 FP32 UB 目的
  行距 128→144（512→576 B），AIV 按新行距读取。
- **精度全过**：标准、原地更新、0/127/128/129、255/256/257、负分数、
  全零、FP32 近分。
- **性能中性偏负**：候选 397.63/397.24 µs，p80 396.85/396.14，
  **+0.20%/+0.28%**。
- PMU：Fixpipe 232.76→237.14 µs，task 403.79→404.08，MTE2/GM→L1 不变；
  行距不是 Fixpipe 差距的成因。
- 本轮 CANN 363.12/365.72 µs，p80 396.85/396.14，CANN/ours
  0.915/0.923；CANN 跨轮波动（p85 为 397–403）仍需注意。
- ASC sha 与 README 一致：`a95f9dfc…`。
- **不晋升**：下一轮应保留双槽，从减少 L0C→UB 字节或改交接方式入手
  （如更窄的排序键、分段交接），而不是调 UB 行距。

## p87 追加

- 干净构建 `f31c019d`（dev root），设备 5（设备 4 的 P3-a 507035 后换卡
  重跑整组），P3 标准因果输入。候选 `p87_bucket32`：前三轮 radix 找第
  512 名所在高 14 位桶，压缩该桶后三轮低 18 位精排；其余沿用 p80。
- **精度全过**：标准、原地更新、有符号/全零/近并列/边界、CPU 桶参考
  （小桶/大桶/并列/补齐）、设备端大桶与跨桶选取。
- **比 p80 快约 3%**：候选 384.32/383.98 µs，p80 395.84/395.86，
  **−2.91%/−3.00%**；p90 同向（384.64/384.61 vs 396.34/396.06）。
- **仍慢于 CANN**：CANN 362.64/364.83 µs，CANN/ours 0.944/0.950。
- PMU：AIV Vec 290.17→266.31 µs（−23.9），task 402.61→387.88；但
  Fixpipe 232.21→247.40 µs（+15.2），Cube/MTE2/GM→L1 不变。
- ASC sha 与 README 一致：`5dfad67a…`。
- **不晋升**：收益来自选择阶段，但未同时领先 CANN；当前最优仍为 P5
  `p83_decode.py`、P4 `p82_decode.py`、其余 `p80_live_qresident.py`。

## p88 追加

- 干净构建 `f31c019d`（dev root），设备 5/7，P3 标准因果输入。候选
  `p88_hist_quota`：用最后一轮 radix 直方图的阈值 bin 累计计数 `C`
  直接算并列配额 `C - rank`，省掉阈值后数 `x > lo` 的整行扫描。
- **指导脚本修正**：`bins` 的 `vci` 需用 int32（`vcadd` 对 int16 加宽）；
  配额 `C` 应取 `min{cum | cum > rank}`，不是 `max{cum | cum <= rank}`。
- **精度全过**：标准、原地更新、有符号/全零/近并列/边界、CPU 桶参考、
  设备端大桶与跨桶选取。
- **比 p87 快约 2.4%，比 p80 快约 5.4%**：p88 375.06/374.38/374.51 µs，
  p87 384.06/383.62/383.97，p80 396.01/396.24/395.74。
- **仍慢于冷态 CANN**：独立进程 CANN 362.81/362.86/362.68 µs，p88
  落后约 3.2%；配对轮 CANN 404–405 µs 为热态，不作晋升依据。
- PMU：AIV Vec 266.22→258.49 µs（−7.7），task 388.26→378.53；
  Fixpipe 246.32→246.72，Cube/MTE2/GM→L1 不变。
- ASC sha：p87 `5dfad67a…`，p88 `6cde696c…`。
- **不晋升**：当前最优仍为 P5 `p83_decode.py`、P4 `p82_decode.py`、
  其余 `p80_live_qresident.py`。

## p89 追加

- 干净构建 `f31c019d`（dev root），设备 5。完整入口
  `indexer_fwd_v41.py` 把标准 P3 接到 p88 实卡修正版，P4/P5 走
  p82/p83，其余走 p80；生成器与 `runs/p88-develop` 逐字节一致。
- **八例精度全过**：P1–P8 correctness 均 pass；P3 动态长度、负分数、
  近分、并列、大桶、跨桶全部通过。
- **P3 稳定提速**：current 396.35/395.74 µs，p88 375.50/374.36，
  **−5.26%/−5.40%**；CANN 363.41/364.26。
- **其他用例在噪声内**：p50 差 +0.1–0.35 µs（P1 +0.6%、P2 +0.06%、
  P4 +1.2%、P5 +1.8%、P6 +0.8%、P7 +0.9%、P8 +0.8%），小于同一
  baseline 跨轮波动（P5 15.02↔15.66 µs，0.64 µs）。
- 合并入口 `p89_entry.py`（P3 分支并入 p83 dispatch）对照：P3 −5.21%，
  其余差值同量级，确认回退来自入口检查/测量波动而非 p88 kernel。
- ASC sha：p88 `6cde696c…`；入口 `4b7307be…`。
- **晋升 p88**：P3 当前最优改为 p88（经 p89 入口）；P5 仍为
  `p83_decode.py`、P4 为 `p82_decode.py`、其余为
  `p80_live_qresident.py`。CANN 冷态仍领先约 3%。

## p90 追加

- 干净构建 `f31c019d`（dev root），设备 5/6/7。P3 候选 `p90_radix7`：
  两次 7 位粗扫描代替 p88 的三次 6 位扫描，得到同一高 14 位阈值桶；
  桶内仍用原始 FP32 键三轮精排，保留直方图配额、索引升序、时变长度、
  FP32 score 与 Fixpipe 双槽。
- **精度全过**：标准、原地更新、有符号/全零/近并列/边界、CPU 桶参考、
  设备端大桶/并列/跨桶。
- **P3 比 p88 快 5.5%，首次快于冷态 CANN**：p90 354.35/353.62 µs，
  p88 374.84/374.28（−5.46%/−5.53%），p80 396.66/395.68
  （−10.66%/−10.63%）；冷态 CANN 362.53–362.66，p90 快约 2.3–2.5%。
- PMU：AIV task 374.74→355.80，AIV Vec 258.07→253.75，task
  378.40→360.12；Fixpipe/MTE2 略增，Cube 不变。
- **八例回归通过**：P1–P8 精度全过；P3 公开路径 396.86→354.79
  （−10.60%）；其余形状 +0.1–0.35 µs，在 baseline 跨轮噪声内。
- P7 诊断：public current 18.06/17.97、bound 17.96/17.78、CANN
  19.08/18.54；绑定比 CANN 快 4–6%，但比 current 只快约 1%。PR33
  bf16_tile256 10.12 vs bf16_unsharded 13.26（分片快 1.31×）。
- ASC sha：p90 `90529253…`，与 README 一致。
- **晋升 p90**：P3 当前最优为 `p90_radix7`（经 p90 入口）；P5 仍为
  `p83_decode.py`、P4 为 `p82_decode.py`、其余为
  `p80_live_qresident.py`。

## p91 追加

- 干净构建 `f31c019d`（dev root），设备 5。候选 `p91_long_sharded`：
  P6–P8 连续 BF16 长 decode 改为单次设备提交，28 个 mixed block 均分
  128 个 N256 score tile，Q 驻 L0A、K 单 L0B 槽 + 双 L1 槽；同提交内
  8 个 AIV 各对 4096 个连续 key 做精确 FP32 top-512，再由一个 AIV 对
  最多 4096 个候选精确归并。
- **精度全过**：P6/P7/P8 标准、P7 动态长度 0/1/511/512/513/4095/
  4096/4097/28673/32767/32768、负分数、全零并列、输出持有均 pass。
- **性能明显回退，不晋升**：P6 21.22/21.29、P7 21.18/21.39、
  P8 21.26/21.17 µs；current 18.64/18.60、18.72/18.71、18.59/18.62，
  三例两轮反序稳定慢 **13–16%**。CANN 18.33–18.53 µs，
  CANN/ours 约 0.86–0.88。
- ASC sha `0c0fed97…` 与 README 一致；两次跨核交接的写回、到达、
  等待、读回顺序均正确。回退归因于 8 路 FP32 分片选择加一次
  4096 候选跨核归并，相对现有单次全局选择多出固定开销。
- **不晋升**：P6–P8 继续沿用 p90 完整入口（实际落到
  `p80_live_qresident.py`）。当前最优仍为 P3 `p90_radix7`、
  P5 `p83_decode.py`、P4 `p82_decode.py`、其余 `p80_live_qresident.py`。

## p92 追加

- 干净构建 `f31c019d`（dev root），设备 5。候选 `p92_long_radix8`：
  在 p91 八分片拓扑下，把局部 top-k 与归并改成四轮 8 位直方图
  （每轮 BIN0/BIN1 处理 256 桶），最后一轮直接算并列配额，去掉 p91
  的整行严格大于阈值计数扫描；保留 32 位精确键、原始 FP32 值、
  动态长度、较小索引优先与升序输出。
- **4K 单独对照明显变快**：p50 随机 6.074→5.296（−12.8%）、近分
  6.018→5.049（−16.1%）、全零并列 5.968→4.709（−21.1%）；精度全过。
- **整核收益不足，不晋升**：P7 两轮反序 p92 21.04/21.11 µs，p91
  20.78/21.08，current 18.74/18.66，CANN 17.76/18.55。p92 相对
  current 慢 **12.3%/13.1%**，相对 p91 仅 +1.2%/+0.2%。
- 选择器被 score 阶段掩盖；交接流量约 320 KiB（score 写读各 128 KiB、
  候选写读各 32 KiB）。ASC sha：整核 `cffed726…`、4K p91
  `fc6d8a1c…`、4K p92 `d6970a0c…`，整核与 README 一致。
- 按 README 不跑 `--full`。**不晋升**：P6–P8 继续沿用 p90 完整入口
  （实际落到 `p80_live_qresident.py`）。当前最优仍为 P3 `p90_radix7`、
  P5 `p83_decode.py`、P4 `p82_decode.py`、其余 `p80_live_qresident.py`。

## p93 追加

- 干净构建 `f31c019d`（dev root），设备 5。诊断轮，无新候选、不晋升。
  同一进程内配对 current_public/current_bound、p92_public/
  p92_reuse_work/p92_bound 与 CANN。
- **当前两提交 kernel 公开→预分配只省约 0.55 µs**：18.04/18.13 →
  17.49/17.57（−3.0%/−3.1%）。
- **p92 公开→复用工作区省约 2.4–2.5 µs**：17.87/17.94 →
  15.50/15.43（−13.2%/−14.0%）；再预分配输出只再省约 0.14 µs。
- **复用工作区后 p92 明显领先**：15.50/15.43 µs，比 current_public
  快 14.1%/14.9%，比 CANN（18.02/18.57）快 16.2%/20.4%
  （CANN/ours 1.162/1.204）。p92_public 本身也略快
  （−0.95%/−1.05%），在噪声边缘。
- PMU：当前两 kernel 9.00+11.42=20.42 µs，p92 单核 17.72 µs
  （−2.70）；AIV vec 10.04→8.36，MTE2 6.88→4.74，Fixpipe 0.54→4.19。
- 与 p92 轮的 21.04/21.11 差异归因于设备状态/同进程共存 kernel；
  本轮同一进程五路配对是开销拆分的可靠依据。
- 预分配后 p92 已明显快于当前，不需要先改 score 归属；下一轮优先把
  “复用工作区”做成公开路径。**当前最优不变**：P3 p90_radix7、
  P5 p83、P4 p82、其余（含 P6–P8）p80。

## p94 追加

- 干净构建 `f31c019d`（dev root），设备 5。候选 `p94_public`：公开入口
  按设备 + 当前 stream ID 缓存一块 160 KiB 工作区（最多 32 组），每次
  调用仍接收本次 Q/K/weights/实时 lengths 并返回独立输出；
  `p94_fresh_arena` 每次调用只分配一块同布局工作区。
- **复用确实省时间，但公开路径 Python 开销把它吃掉**：P7 p94_public
  19.57/19.01 µs，p92_public 21.47/21.03（复用省约 2.0–2.4 µs），
  但 current 19.13/18.67，p94_public 仍慢 +2.3%/+1.8%。
- **三例都没有稳定提速**：P6 +1.7%/+1.3%，P7 +2.3%/+1.8%，
  P8 −0.3%/+2.9%。不满足“三例都稳定提速”，**不跑 `--full`、不晋升**。
- **单工作区版本更慢**：p94_fresh_arena 22.62–23.54 µs，比 p92_public
  的多次分配还慢 1.7–2.1 µs；保留多次分配布局。
- 与 p93 对照：p93 的 `p92_reuse_work` 15.50/15.43 是预计算 view、无
  per-call stream 查询下测得；p94_public 多出的约 3.5–4.0 µs 来自视图
  创建、`current_device()`、`is_current_stream_capturing()`、
  `current_stream(device)` 与缓存查找。下一步应压这部分公开路径开销。
- 精度全过：P7 动态长度、分片边界、负分数、并列、输出持有、同 stream
  连续调用、双 stream 独立工作区与独立输出全部 pass。
- ASC sha `cffed726…7440a` 与 p92 实卡记录一致。
- **当前最优不变**：P3 p90_radix7、P5 p83、P4 p82、其余（含 P6–P8）p80。

## p95 追加

- 干净构建 `f31c019d`（dev root），设备 5。候选 `p95_merge_bucket`：
  以 p92 为底，只把最终归并换成 p90 精确选择（两次 7 位定位高 14 位
  阈值桶、压缩桶内键、低 18 位精排并取并列配额）；八个局部选择器仍走
  p92 四轮字节 radix。score、缓冲、两道交接、动态长度、FP32 分数与
  升序索引沿用 p92。
- **归并略快但整核收益在噪声内**：预分配 p95_bound 15.01/14.94 vs
  p92_bound 15.04/14.97（−0.14%/−0.19%）；公开 p95_public
  20.65/20.44 vs p92_public 20.53/20.34（+0.56%/+0.50%）。
- **公开入口仍明显慢于当前**：p95_public 相对 current 18.56/18.51
  慢 +11.2%/+10.4%；预分配 p95_bound 比 current 快 19.1%/19.3%，
  但被公开路径开销抵消。
- PMU：p92 task 18.13 → p95 17.91 µs（−0.22）；AIV0 17.41/vec 8.36
  → 17.24/8.06；其余分片 AIV 约 13.04→13.15、vec 约 5.0 不变。
  归并缩短只削 AIV0 的 0.17 µs，其余分片略升。
- 精度全过（动态长度、分片边界、负分数、全等并列、跨分片 FP32 近分
  并列、padding、输出持有）。ASC sha `1168bd9b…` 与 README 一致。
- **不晋升、不跑 `--full`**：归并不是整核关键路径。当前最优不变：
  P3 p90_radix7、P5 p83、P4 p82、其余（含 P6–P8）p80。

## p96 追加

- 干净构建 `f31c019d`（dev root），设备 5。候选 `p96_pr33_exact`：从
  p92 单提交融合核出发，同时替换八个局部选择和最终归并——原始 FP32
  排序键取高 16 位，两轮字节累计直方图找阈值桶，压缩桶内键后用剩余位
  精排；保留 FP32 分数、相同分数按原索引保留配额。
- **预绑定 kernel 明显变快**：p96_bound 13.30/13.04 µs，p92_bound
  14.99/15.04（**−11.3%/−13.3%**）；相对 current 19.10/18.54 快
  30.4%/29.7%；CANN/ours 1.338/1.421。
- **公开入口没有收益**：p96_public 20.89/20.44，p92_public
  20.81/20.47（+0.34%/−0.14%），相对 current 慢 +9.3%/+10.3%。
  公开入口约 20 µs 已是 **host-bound**，kernel 省下的 1.7–2.0 µs 被
  分配/视图/提交开销完全掩盖。
- PMU：p92 task 18.34 → p96 16.90 µs（−1.45）；AIV0 17.66/vec 8.40
  → 16.21/6.51；其余分片 AIV 13.30/vec 5.0 → 12.87/vec 3.9。
- 精度全过（动态长度、分片边界、带符号、全等并列、跨分片 FP32 近分、
  padding、输出持有）。ASC sha `f0c8b40a…` 与 README 一致。
- **不晋升、不跑 `--full`**：公开入口未稳定快于当前。p96 是目前
  P6–P8 最强的 kernel，下一轮应接到低开销 prepared/绑定接口。
  当前最优不变：P3 p90_radix7、P5 p83、P4 p82、其余（含 P6–P8）p80。

## p97 追加

- 交付验收轮，无新 kernel。入口 `delivery/indexer_topk.py` 复用
  p90/p83/p82/p80 组合。干净构建 `f31c019d`，CANN 9.2 `li920`。
- **八例精度全过**；七份工作机 ASC 与 README 预验证一致（P1
  `d4c5a7b3`、P2 `9fc381ae`、P3 `90529253`、P4 `d6fbe0c0`、
  P5 `6b7eed7e`、长 decode score `4e32eea7`、top-k `d9528d48`）。
- **稳定领先 CANN（两轮 p50/p90 都更低）**：P1（1.25×/1.21×）、
  P2（1.07×/1.07×）、P3（1.14×/1.03×；冷态 CANN 362.89，
  1.026×）。
- **P5 两轮领先但 CANN 轮 b 离群**（23.18 µs）；**P4 两轮方向相反**
  （CANN 轮 a 12.08 异常快）；**P6–P8 仍由 CANN 领先**
  （CANN ÷ 交付 0.96–0.97×）。
- 运行中 `bench_spec.fp4_fake_quant` 在计时区外间歇报 `507035`
  （设备 5 P2-b、设备 6/7 P3）；最终设备 5 逐例重试完成整轮，
  P2-a/P3-a 各重试一次。失败日志已保留。
- **当前最优不变**：P3 p90_radix7、P5 p83、P4 p82、其余（含 P6–P8）
  p80；交付入口 `delivery/indexer_topk.py`。

## PR #34 晋升（kernel-only 性能指标）

- 用户决定：最优算子按 PR #34 来，性能指标采用 kernel-only
  `do_bench(backend="msprof")`（只计设备内核时间）。
- 交付入口 `delivery/indexer_topk.py` 改为直接导出
  `delivery/pr34_indexer/`（tilelang 分支 `84c4bab5` 的
  `indexer.py`、`_kernels.py`、`__init__.py`）。
- 八例精度全过（独立 FP32 参考）。卡 4，CANN 9.2 `li920`，
  TileLang `f31c019d`，单位 µs：
  P1 15.1/19.5（1.291×）、P2 204.9/242.9（1.185×）、
  P3 359.3/417.6（1.162×）、P4 7.0/11.1（1.588×）、
  P5 12.0/14.4（1.200×）、P6 8.8/18.1（2.050×）、
  P7 9.0/18.1（2.024×）、P8 9.0/18.2（2.024×）。
- 公开入口端到端仍约 26 µs（P6–P8）：长 decode 是 score、select
  两次提交，host 开销约 17 µs；按完整公开调用计时会慢于 CANN。
  该口径仅作参考，不作为本轮指标。
- 当前最优：PR #34（全部 P1–P8）。

### PR #34 MFU / BWU（kernel-only）

- 口径：useful FLOP = 2·B·H·D·Σ visible(s)，只计 score GEMM；
  bytes = Q+K+W+lengths+输出，长 decode 加 logits 写+读，短 decode
  加 scratch。峰值 Cube bf16 378 TFLOPS、HBM 1.6 TB/s，平衡点
  236 FLOP/B。
- P1：MFU 9.41%、BWU 22.25%、AI 99.9（访存受限，下限 3.36 µs）。
- P2：MFU 44.36%、BWU 15.68%、AI 668.5（计算受限，下限 90.9 µs）。
- P3：MFU 50.62%、BWU 18.06%、AI 662.1（计算受限，下限 181.9 µs）。
- P4：MFU 0.63%、BWU 4.94%、AI 30.3（小 shape 固定开销，下限 0.35 µs）。
- P5：MFU 5.92%、BWU 46.09%、AI 30.3（下限 5.53 µs）。
- P6：MFU 8.07%、BWU 61.53%、AI 31.0（下限 5.41 µs）。
- P7/P8：MFU 7.89%、BWU 60.16%、AI 31.0（下限 5.41 µs）。
- 结论：P2/P3 计算受限，离 roofline 约 2 倍；P6–P8 访存受限，
  离 roofline 约 1.6 倍；P4/P1 小 shape 固定开销主导。

### PR #34 P6–P8 计时修正（2026-12-08）

- `do_bench(backend="msprof")` 的解析器按 kernel 名聚合；score 和
  select 都叫 `main`，两者都有记录时只取 AIC 记录
  （`dur_list = aic_list or aiv_list`），丢掉 AIV-only 的 select。
- `msprof op` 实测 P6：score 9.12 µs + select 11.12 µs = 20.24 µs；
  CANN `LightningIndexerV2` 是单 kernel，18.2 µs。P6–P8 实际由
  CANN 领先（CANN ÷ ours 0.89–0.90×），此前 2.05×/2.02× 作废。
- 修正后 P6–P8：MFU 3.51%、BWU 26.75%、AI 31.0、roofline 下限
  5.41 µs（headroom 3.74×）。
- P1–P5 是单 kernel，数字仍有效；P3 用 msprof op 复核 358.13 µs
  vs do_bench 359.3 µs，差 0.3%。
