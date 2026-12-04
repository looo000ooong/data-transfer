# p84 轮次：定位 P3 约 32 µs 的差距

来源：`todo/p84/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` dev root），设备 4。对照 p79（写死标准
因果长度）与 p80（实时长度），同一 P3 标准输入、BF16 Q/K、top-512。

## 1. 结论先行

1. **p79 并不更接近 CANN**：p79 400.95/400.49 µs，p80 397.09/396.58 µs，
   p80 反而快约 1%。
2. **两版都落后 CANN 约 9%**：CANN 362.65/364.17 µs，CANN/ours
   0.913/0.918。
3. **差距不在动态长度**：p80 的 live lengths 只带来约 4 µs 差异，且方向
   更快；p79→p80 的 Fixpipe 253→230 µs 可解释。
4. **结构差异集中在 Fixpipe**：Cube 两版几乎相同（193.6 vs CANN 195.5），
   但我们的 Fixpipe 230–253 µs（58–63%），CANN 仅 120.7 µs（29.6%）。
5. 我们的 MTE1 41 µs、MTE2 202–211 µs、GM→L1 12.4 MB，均低于 CANN 的
   137 µs、262 µs、26.1 MB；即用更少搬运换来了更多 L0C→UB 时间。
6. **计数口径**：CANN profiler task 417.4 µs 高于其计时 363–364 µs，
   计数只用于定位结构差异。
7. **下一轮方向**：按 README，先做 score 交接的单项候选，减少
   L0C→UB/Fixpipe 字节或改交接布局，保持 FP32 排名与值。
8. 本轮仅诊断，不晋升。

## 2. 精度与 ASC

- `P3-a.log`：p79、p80 的 `correctness: pass`。
- ASC SHA256 与历史/README 一致：
  - p79 `052dc32b6c4a3e4fbd2ba7160621b39fd6e85e18c9089591cc8f3085d39b69e3`
  - p80 `9a6dc48e13811209dcbf3c9f1469344a10ea2ee38782a9208281cd1bf0d74bdb`
- 两版均为 M256×N128×K128、Q 在 K 循环外驻留、FP32 Fixpipe、精确 FP32
  选择；p80 额外读取实时长度。

## 3. 配对计时（µs，p50，20 次/样本，16 轮）

| 变体 | 轮 a | 轮 b |
|---|---:|---:|
| `p79` | 400.95 | 400.49 |
| `p80` | 397.09 | 396.58 |
| CANN | 362.65 | 364.17 |

- p80 vs p79：−0.96% / −0.97%。
- p80 vs CANN：+9.49% / +8.91%。

## 4. PMU（28 AIC / 56 AIV）

| 变体 | task µs | Cube (占比) | Fixpipe (占比) | MTE1 (占比) | MTE2 (占比) | GM→L1 |
|---|---:|---:|---:|---:|---:|---:|
| p79 | 404.44 | 193.63 (48.2%) | 253.09 (63.0%) | 41.12 (10.2%) | 211.45 (52.7%) | 12352 KB |
| p80 | 402.78 | 193.63 (48.5%) | 230.23 (57.7%) | 41.59 (10.4%) | 202.26 (50.7%) | 12357 KB |
| CANN | 417.42 | 195.49 (47.9%) | 120.72 (29.6%) | 137.09 (33.6%) | 262.30 (64.2%) | 26081 KB |

- Cube 持平，GEMM 不是差距来源。
- Fixpipe 约 2 倍于 CANN，是最大结构差异。
- MTE1/MTE2/GM→L1 均低于 CANN，不是搬运不足。
- CANN 的 profiler task 高于计时值，计数仅作线索。

## 5. 判读

- 32 µs 的差距不是 live-length 开销，也不是 Cube；p79 写死长度反而略慢。
- 我们的 score 交接把 FP32 结果从 L0C 搬到 UB 的代价约为 CANN 的两倍，
  而 CANN 选择用更多 MTE1/MTE2 搬运来换取更低的 Fixpipe。
- 因此首个候选应针对 score 交接：缩小 L0C→UB 的字节数（例如先打包成
  更窄的排序键）或改变交接布局，同时保持 FP32 排名与值。

## 6. 产物

- `runs/p84-develop/raw/`：`environment.log`、`run.log`、两版 ASC、
  `asc.sha256`、`P3-lower.log`、`P3-a.log`、`P3-b.log`、三组 PMU CSV 与
  `pmu-*.log`、`msprof-op-help.txt`
- `RESULT.md`、`summary.json`
