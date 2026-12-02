# p46 轮次：按设备任务拆分候选

来源：`todo/p46/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4`。控制组固定 p43 `hybrid`。

## 1. 结论先行

1. **`compact_lengths` 通过 P2/P3 精度，且略快。**
   - P2：237.28 → 236.13 µs（−0.49%）。
   - P3：457.69 → 455.08 µs（−0.57%）。
   - 收益来自每个 query 的长度广播从 64 个 int32 降到 8 个（32 字节对齐）。
2. **P3 融合 kernel 的流水已采到**（msprof，mix，28 blocks，472.2 µs）：
   - AIV Vec 65.6%、AIC Fixpipe 53.8%、AIC Cube 49.9%、AIC MTE2 50.5%。
   - AIV 向量是最忙的一段；C/V 区间重合只说明核同时活跃，top-k 并未完全隐藏。
3. **P1 恒等输出本轮未落地**（与 p44/p45 同一项）。方案已明确：用 p41 M-split
   的整行所有权，把有效 score、顺序索引和无效填尾写进同一 kernel。
4. **P4–P8** 沿用 p45 的设备任务证据：P4/P5 busy 已小于 CANN，墙钟差在
   launch 间隔；P6 的 top-k 单段最大。

## 2. compact_lengths（p46 第 3 项）

`build.py` 生成 `hybrid` 与 `compact_lengths`，差异：

- `cl_pack` 形状 `(m, 64)` → `(m, 8)`；
- `length_pair` `(1, 64)` → `(1, 8)`；
- `cl_pack[row:row+2, 0:64]` → `0:8`；
- `vis[:, None].expand(m, 64)` → `expand(m, 8)`。

验证命令：

```bash
python ../p40/validate.py "$OUT/sources" P2 hybrid compact_lengths
python ../p40/validate.py "$OUT/sources" P3 hybrid compact_lengths
```

| case | hybrid | compact_lengths | 变化 | CANN |
|---|---|---|---|---|
| P2 | 237.28 µs | 236.13 µs | −0.49% | 216.97 µs |
| P3 | 457.69 µs | 455.08 µs | −0.57% | 388.96 µs |

- 两者精度均 pass（独立参考）。
- 仍会调用 `BroadcastTo`；本轮只验证了少搬元数据的收益，未尝试消除该辅助任务。

## 3. P3 融合 kernel 流水（p46 第 2 项）

命令（设备 4，真实 kernel 名 `main_kernel`）：

```bash
msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory \
  --kernel-name=main_kernel --launch-count=1 --replay-mode=kernel \
  --output="$OUT/P3-diag" \
  /home/w00933195/tileops-venv/bin/python profile_case.py \
  /tmp/indexer-p43/sources/hybrid.py --case P3
```

`OpBasicInfo.csv`：`main_kernel, mix, 472.195 µs, Block Dim 28, Mix Block Dim 56`。

`PipeUtilization.csv`（84 个 block/subblock 行的均值）：

| 指标 | 均值 | 最大 |
|---|---|---|
| aiv_vec_ratio | 0.656 | 0.669 |
| aic_fixpipe_ratio | 0.538 | 0.547 |
| aic_cube_ratio | 0.499 | 0.505 |
| aic_mte2_ratio | 0.505 | 0.512 |
| aiv_scalar_ratio | 0.102 | 0.105 |
| aiv_mte2_ratio | 0.121 | 0.125 |
| aiv_mte3_ratio | 0.075 | 0.077 |
| aic_scalar_ratio | 0.057 | 0.061 |

- AIV Vec 是最忙的 65.6%，与 E15「临界路径是 AIV 向量工作量」一致。
- AIC Fixpipe 53.8%，说明 Fixpipe 也接近半忙，但低于 Vec。
- 下一步若要压 P3，应优先减少 AIV 向量指令（top-k 扫描/epilogue），
  而不是再调 Cube/Fixpipe。

## 4. P1 恒等输出（p46 第 1 项，未落地）

- 设备证据（p45）：score C/V 约 15.9 µs，独立 top-k 约 7.49 µs。
- 方案：从 p41 M-split epilogue 起步，两个 AIV 各写一条 query；
  lengths 先 GM→UB（成对、32 字节对齐）；用 mode-1 M-split 输出映射确定
  各自行；恒等输出 VF 写顺序索引，UB→GM copy 写回；物理宽度 256。
- 本轮未实现，原因是需要新写一个 P1 专用 kernel（不是改分派条件），
  且要离线核对行映射与 launch。已列入 TODO。

## 5. P4–P8（p46 第 4 项）

沿用 p45 设备任务：

| case | ours busy | CANN busy | 性能比 |
|---|---|---|---|
| P4 | 5.70 | 9.77 | 1.72 |
| P5 | 9.25 | 11.00 | 1.19 |
| P6 | 17.39 | 16.84 | 0.97 |
| P7 | 17.35 | 16.27 | 0.94 |
| P8 | 17.13 | 15.74 | 0.92 |

- P4/P5 busy 已小于 CANN，避免以牺牲 K 分片并行换单 launch。
- P6 的 top-k 单段 10.98 µs，是最大分段，需单独采集。

## 6. 产物

- `runs/p46-develop/sources/`：hybrid.py、compact_lengths.py
- `runs/p46-develop/raw/`：P2/P3 validate 日志、P3 msprof 日志
- `runs/p46-develop/raw/P3-diag/`：PipeUtilization 等 8 个 CSV
