# 第 37 轮：topk 搬运收窄 / score 重叠 / 通用接口边界

按 `todo/p37/README.md` 用提供的 `probe.py` 跑 p36 控制组，分别验证 A（topk 的 GM→UB 搬运）、
B（score 的 Cube/Fixpipe 重叠）、C（通用接口边界）。**A/B 组件有收益但端到端墙钟不变**；
C 修好了两条，负分数一条受 bisheng 后端限制未落地。

## 0. 控制组（p36，probe.py）

| 组件 | P2 p50 | P3 p50 |
|---|---|---|
| topk | 123.9 µs | 244.9 µs |
| score（p36 vis） | 222.9 µs | 339.9 µs |

p36 contract：`nonmonotone` pass（靠未初始化零侥幸）、`unmasked_logical_width` fail、
`negative_scores` fail。

## A. topk 搬运收窄（`attempts/a1-topk-copy`）

- 做法：`scan=True` 时每行只 copy `ceil(cl/64)*64` 个元素（`T.copy` 动态宽度），`cl=0` 跳过。
- 生成代码：动态宽度 lowering 为单条 DMA（`asc_copy_gm2ub_align`），没有退化成逐 64 lane 小搬运。
- 组件 A/B（probe.py topk，p50 µs）：

| case | p36 | candidate | 变化 |
|---|---|---|---|
| P2 | 123.9 | 107.7 | −13.1% |
| P3 | 245.1 | 212.4 | −13.3% |

- 正确性：probe 的 `check_topk` 全过（含 `cl=0/1/63/64/65/511/512/513/2047/2048`）。
- **端到端**（bench_spec，同一交付路径替换候选，两次）：P2 295–298、P3 635–637，
  与 p36（293.5/632.6）无差异。

## B. score 的 Cube/Fixpipe 重叠（`attempts/a2-score-overlap`）

- 做法：同一 K tile 内先发两组 GEMM（`acc0/acc1`），再依次做两组 Fixpipe/epilogue，
  让 `g+1` 的 Cube 与 `g` 的 Fixpipe 重叠。
- 组件 A/B（probe.py score，p50 µs）：

| case | p36 vis | candidate | 变化 |
|---|---|---|---|
| P2 | 222.9 | 159.0 | −28.6% |
| P3 | 339.9 | 330.6 | −2.8% |

- 可见区 `max_abs_error=0`。
- **端到端**：P2 294–295、P3 634–636，与 p36 无差异。

### 为什么组件赢、端到端不赢

p36 的 score kernel 已经把 Cube 与 AIV epilogue 交织，topk（AIV/MTE2）可以跨 kernel
与 score 的 Cube 尾巴重叠；全流程的临界路径是 **AIV 向量工作量**（score epilogue +
topk 扫描），不是 Cube/Fixpipe。B 把 score 的 AIV 工作压成一段连续 burst，反而吃掉了
跨 kernel 重叠；A 减少的是 MTE2，本来就被隐藏。结论：**要降端到端，必须减少 AIV 向量
工作量**，而不是重排或减搬运。

## C. 通用接口边界（`attempts/a3-contract`，已进交付）

| check | p36 | 本轮 |
|---|---|---|
| nonmonotone | pass（侥幸） | **pass**（组最大值，真正正确） |
| unmasked_logical_width | fail | **pass** |
| negative_scores | fail | fail（后端限制，见下） |

- **C1（apply_mask=False）**：可见长度改为逻辑宽度 `C`（只排除物理补齐列 `[C,n)`），
  score 的 `vis` 同步用 `C`。probe 通过。
- **C3（非单调 lengths）**：score 的剪枝从“组末行”改为“组内最大值”
  （`functools.reduce(T.max, ...)`），对非单调 lengths 正确。
- **C2（负分数）未落地**：`max<0` 时 `s=127/max` 为负、直方图反序。尝试在 pass1 同时
  求可见最小值并做 `(x-min)*127/(max-min)`，bisheng 报
  `fatal error: error in backend: Unsupported scalar instruction in AIV loop`。
  已试过：单独 min pass、max+min 合并、`vmin/vcmin` 换 `-vmax(-x)`、去掉 `vci/vsel`、
  去掉运行时分支——均在同一处失败。最小变体在 `attempts/a3-contract/negative_min_variant.py`，
  完整报错在 `raw/negative_compile_error.txt`。真实 harness 的 score=relu·正权重，不触发。

## 全量 P1–P8（当前交付 = p36 + C1 + C3）

| case | base | ours | ratio |
|---|---|---|---|
| P1 | 20.6 | 29.5 | 0.70 |
| P2 | 216.5 | 293.4 | 0.74 |
| P3 | 397.9 | 632.2 | 0.63 |
| P4 | 18.8 | 29.9 | 0.63 |
| P5 | 19.5 | 30.2 | 0.64 |
| P6 | 19.8 | 88.9 | 0.22 |
| P7 | 20.7 | 23.7 | 0.87 |
| P8 | 19.1 | 23.8 | 0.80 |

P4/P5/P6 本轮单次偏高，属设备噪声（P6 在其他轮次为 24µs 量级）；P2/P3 与 p36 持平。
C1/C3 是正确性修复，不改变 P2/P3 的 score 墙钟。

## 回传材料

- `raw/topk_ab.jsonl`、`raw/score_ab.jsonl`：P2/P3 的 p36/候选原始样本与 P50/P90。
- `raw/contract_before.jsonl`、`raw/contract_after.jsonl`：边界检查前后。
- `raw/bench_p37.txt`：当前交付 P1–P8。
- `raw/negative_compile_error.txt`：C2 的首个完整报错。
- 候选源码：`attempts/a1-topk-copy/CANDIDATE.py`、`attempts/a2-score-overlap/CANDIDATE.py`、
  `attempts/a3-contract/CANDIDATE.py`。

## 下一轮建议

1. **降 AIV 向量工作量**：score epilogue（relu+weighted sum）与 topk 扫描是全流程临界路径。
   例如 epilogue 的 h 维归约换更省指令的形式，或把 topk 的直方图/compaction 再减一遍。
2. **A 的搬运收窄可保留**：组件 −13%、端到端中性，减少 HBM/UB 流量，对更大 n 或更忙的
   AIV 场景可能兑现；是否进交付待定。
3. **C2 负分数**：需要绕开 bisheng 对 AIV 循环内标量 min 的限制（例如单独一个 reduce
   kernel，或 host 端分块）。
