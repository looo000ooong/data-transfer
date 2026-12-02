# p48 轮次：P1 删除 lengths 打包，P3 向量阶段

来源：`todo/p48/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4`。

## 1. 结论先行

1. **`p1_live_lengths` 成功，P1 大幅提速。**
   - p50 **14.82 µs**，CANN 23.57 µs，性能比 **1.59**。
   - 设备 busy **13.54 µs**、span **13.54 µs**（无空档），只剩 2 路
     `main_kernel`（AIC/AIV 13.52 / 13.54 µs）。
   - `BroadcastTo` 已消失：每个 AIV 直接读自己的一个 int32 lengths。
2. **边界与原地修改全部通过**：sweep 0–256、相邻行不同、原地修改后重跑、
   两个独立 lengths tensor，值/升序索引/无效槽均正确。
3. **P2–P8 与 hybrid 同路径**，精度全过；同轮性能比 0.82–0.98。
4. **P3 向量阶段本轮未采**（InstrTimeline/分阶段标记）；p46 的 AIV Vec 65.6%
   仍是主要依据。

## 2. P1 结果

| 版本 | p50 (µs) | CANN (µs) | 性能比 | 设备 busy (µs) | 设备任务 |
|---|---|---|---|---|---|
| hybrid（p43） | 25.61 | 22.49 | 0.878 | 23.38 | 3 launch |
| p1_identity（p47） | 30.85 | 22.49 | 0.729 | 15.38 | BroadcastTo + main×2 |
| p1_live_lengths | **14.82** | 23.57 | **1.59** | **13.54** | main×2 |

- `p1_live_lengths` 删除 host 侧 `vis[:,None].expand(512,8).contiguous()`；
  kernel 里 `T.dual_copy(cl[row:row+qg], length_pair)` 直接读实时 lengths。
- 设备 span 等于 busy：没有辅助任务，也没有 launch 空档。
- 指针缓存不再需要，原地修改 lengths 后重跑结果正确。

## 3. P1 边界测试

`/tmp/p48_edge.py`（直接调用 `p1_live_lengths`，逐行比对索引与有效值）：

| 用例 | 结果 |
|---|---|
| sweep 0..256（512 行） | pass |
| 相邻行不同（0,256,1,255,63,64,…） | pass |
| 原地修改：64 → 200 后重跑 | pass |
| 两个独立 lengths tensor | pass |

## 4. P1–P8 同轮结果（p1_live_lengths）

| case | p50 (µs) | CANN (µs) | 性能比 |
|---|---|---|---|
| P1 | 14.82 | 23.57 | 1.59 |
| P2 | 237.96 | 216.98 | 0.912 |
| P3 | 458.22 | 394.18 | 0.860 |
| P4 | 21.15 | 19.17 | 0.906 |
| P5 | 23.84 | 19.42 | 0.815 |
| P6 | 21.68 | 19.96 | 0.920 |
| P7 | 21.85 | 19.85 | 0.909 |
| P8 | 21.84 | 21.33 | 0.976 |

- P4/P5/P6 首轮出现设备噪声（P4 31.85、P5 57.79、P6 31.10），复测后为上表数值。
- 所有 case 独立参考精度 pass。

## 5. P3 向量工作（p48 第 2 项）

- 本轮未采 InstrTimeline/分阶段标记。
- p46 已采：`main_kernel, mix, 472.195 µs, 28 blocks`；
  AIV Vec 65.6%、AIC Fixpipe 53.8%、Cube 49.9%。
- 下一步按 Harness `ascend950-device-profiling` 把 epilogue 与 selector
  对应到同一构建，记录采样覆盖、阶段耗时、活跃 lane；缺指令时序则用同布局
  单变量探针。

## 6. 产物

- `runs/p48-develop/sources/`：p1_identity.py、p1_live_lengths.py
- `runs/p48-develop/raw/`：P1–P8 日志、P1 边界日志、P1 设备 trace 日志
- P1 设备 trace 原始数据在 `/tmp/indexer-p48/P1-trace/`
