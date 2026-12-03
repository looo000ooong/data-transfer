# p67 轮次：分开验证 P3 两侧 MTE2 的预取

来源：`todo/p67/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4/5/6`（多轮 507035，控制 trace 最终在设备 6 取得）。
对照 p64，两个候选分别改 AIC 与 AIV 的 MTE2 预取：
`p67_k_offset` 用 offset 流水把 K(k+1) 的搬运与 K(k) 的 GEMM/Fixpipe 重叠；
`p67_lengths_prefetch` 把同一组两条 lengths 搬到独立 256B 槽并前移到 epilogue 前。

## 1. 结论先行

1. **两个候选精度与语义全过**：P1–P8 独立精度通过；P2/P3 的 initial、
   in_place_update 全过（edge 首轮多次 507035，换设备复测通过）。
2. **两个候选都明显回退**：
   - `p67_k_offset`：P3 434.43 → **502.74 µs（+15.7%）**，复测 434.37 → 503.55；
     P2 230.90 → **268.65 µs（+16.4%）**。
   - `p67_lengths_prefetch`：P3 434.69 → **462.61 µs（+6.4%）**，复测
     434.62 → 462.49；P2 230.70 → **242.66 µs（+5.2%）**。
3. **设备主核同向变慢**：P3 单次 trace 主核 AIC/AIV
   p64 427.26/427.28 → k_offset **496.82/496.85**（+16.3%）、
   lengths **457.08/457.11**（+7.0%）；
   AIC cycles 19.19M → 22.00M / 20.42M。
4. **ASC 确认改写生效**：
   - k_offset：K(kt) 搬到槽 `kt&1`，GEMM 读槽 `(kt+1)&1`，两槽间距 65536 bf16；
   - lengths：两条 256B 搬运出现在 `kt` 循环前，控制组在 round 循环内；
   - 但 lengths 版 ASC 从 34.8KB 涨到 **53.2KB（+53%）**，selector 两轮展开。
5. **结论：两个候选都不晋升，保留 `p64_pair_wave_reverse`。**
   预取没有兑现重叠，反而引入额外的同步/阶段开销和代码体积。

## 2. 精度与语义

| 变体 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P2/P3 edge |
|---|---|---|---|---|---|---|---|---|---|
| p64_pair_wave_reverse | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p67_k_offset | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p67_lengths_prefetch | pass | pass | pass | pass | pass | pass | pass | pass | pass |

## 3. 计时（µs，同轮 validate）

| case | p64 | k_offset | 变化 | lengths_prefetch | 变化 |
|---|---|---|---|---|---|
| P1 | 14.63 | 14.67 | +0.3% | 14.61 | +1.2% |
| P2 | 230.90 | 268.65 | **+16.4%** | 242.66 | **+5.2%** |
| P3 | 434.43 | 502.74 | **+15.7%** | 462.61 | **+6.4%** |
| P4 | 20.06 | 20.15 | +0.4% | 19.80 | +1.1% |
| P5 | 18.93 | 18.88 | −0.2% | 18.81 | −0.1% |
| P6 | 19.03 | 19.15 | +0.6% | 19.22 | +0.0% |
| P7 | 19.38 | 19.24 | −0.8% | 19.20 | −0.3% |
| P8 | 19.12 | 19.30 | +0.9% | 19.24 | +0.6% |

- P3 复测：k_offset 434.37→503.55；lengths 434.62→462.49。
- 同轮 CANN：P3 395.8–397.6、P2 216.8–217.7 µs；p64 对照 P3 约 0.911×。

## 4. P3 设备 trace（单次调用）

| 版本 | BroadcastTo (µs) | 主核 AIC (µs) | 主核 AIV (µs) | AIC cycles | AIV cycles |
|---|---|---|---|---|---|
| p64_pair_wave_reverse | 4.18 | 427.26 | 427.28 | 19,190,790 | 38,980,377 |
| p67_k_offset | 3.83 | 496.82 | 496.85 | 22,004,343 | 44,593,211 |
| p67_lengths_prefetch | 3.92 | 457.08 | 457.11 | 20,420,603 | 41,474,097 |
| CANN LightningIndexerV2 | — | 361.90 | 361.93 | 14,688,746 | 33,211,370 |

- 三份候选均为 3 条设备记录（BroadcastTo + 主核 AIC/AIV）；CANN 为 2 条。
- 未取得逐 pipe 的 MTE2×FIXP/CUBE/VECTOR 交集；本轮只报主核总时长与 cycles，
  不从 ASC 顺序推断重叠。

## 5. P5 正对照（仿真）

按更新后的 README 补做 P5 正对照：`msprof op simulator --soc-version=Ascend950PR_9589`，
`--launch-count=2`，`PipeUtilization,ResourceConflictRatio`，输入 P5
（B=16、S=1、C=2048、topk=512），源为 p64。

- 覆盖：launch 0 为 score 核，28 AIC + 56 AIV 全部有 trace；
  launch 1 为独立 top-k，P5 只有 16 行，多数核空闲（span 中位 0.34 µs）。
- AIC 每核中位数（µs）：span 9.98、MTE2 8.79、CUBE 9.06、FIXP 9.05；
  **MTE2∩CUBE 8.77、MTE2∩FIXP 8.77**，即约 **99.8% 的 MTE2 落在 CUBE/FIXP 区间内**。
- AIV 每核中位数（µs）：span 10.22、MTE2 9.31、VECTOR 5.02、MTE3 9.57；
  **MTE2∩VECTOR 4.72**，约 **50.7% 的 MTE2 与 VECTOR 重叠**。
- MTE2 事件：AIC 每轮两条 `MOV_OUT_TO_L1_MULTI_ND2NZ`，各约 1.5–1.7 µs（K/Q）；
  AIV 为 5 条约 1.1 µs 的 128B `MOV_SRC_TO_DST_ALIGNv2`（weights/lengths）。
- 与 P3 设备数据（p65）对比：P3 AIC MTE2 201.6 µs vs cube 228.4 µs（约 88%），
  AIV MTE2 55.7 µs vs vec 293.0 µs（约 19%）。P3 的 AIV MTE2 占比小，
  AIC MTE2 与 cube 接近，才是值得隐藏的流。
- P3 未跑仿真（8192 行，成本过高），因此 P3 的 MTE2×CUBE 交集未量化；
  P5 结果只证明仿真能观察到近满的 AIC MTE2 掩盖。
- 判读：p67_k_offset 没有兑现这种重叠（P3 +15.7%），问题在 offset 流水新增的
  同步/阶段开销，而不是 P3 没有可重叠空间。

## 6. 产物

- `runs/p67-develop/sources/`：p64_pair_wave_reverse.py、p67_k_offset.py、
  p67_lengths_prefetch.py
- `runs/p67-develop/raw/`：P1–P8 日志与复测、P2/P3 edge、三份 P3 ASC、
  lowering 日志、四份 P3 trace 日志与解析结果
- `RESULT.md`、`summary.json`
