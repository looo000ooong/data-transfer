# p75 轮次：验证 prefill 的向量乘加（vmula）

来源：`todo/p75/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` 指向 dev root），设备 4。对照源码为
`p70_p2_n256_stage3`，候选 `p75_vmula` 只改 P2/P3 的加权归约。

构建记录（`raw/build.log`）：

- TileLang：`/home/w00933195/tilelang/tilelang/__init__.py`，HEAD `f31c019d…`；
- 实际加载 `build/lib/libtilelang.so`，sha256 `4efe0a63…`；
- `libtvm_compiler.so` sha256 `466159c3…`；
- 设备：Ascend950PR（A310-50-C00MM304A1，NPU 9579）。

## 1. 结论先行

1. **`p75_vmula` 在 P3 上回退**：两轮 p50 为 484.29 / 481.84 µs，
   对照 447.51 / 448.07 µs，**+8.2% / +7.5%**。
2. 精度 P3 两轮均 pass（独立参考，paired-CANN validate）。
3. 候选未达 README 的“稳定收益”门槛，因此未建 `--full` 输出目录、
   未跑 P2/P3 edge 与 P1–P8。
4. 生成代码仅 4 处 `vadd(vmuls(...))` → `vmula`，并在每个 `j` 循环前
   多一条 `vdup` 权重广播；P3 ASC 76012→76116 B（+104 B）。
5. 全负 score 探针复现既有失败：首行 1024 可见 key 全负时选出 ≥1024 的
   越界索引；与 p75 乘加改动无关（选择器未改）。
6. **候选不晋升，当前最优仍为 `p70_p2_n256_stage3`。**

## 2. 精度与语义

- P3 两轮 validate 均输出 `correctness: pass`。
- 未跑 `--full`：P3 无收益，按 README 不进入边界/全 shape 回归。

## 3. 计时（µs，同轮 validate，p50，paired-CANN）

| round | base | candidate | 变化 | CANN | base/CANN | cand/CANN |
|---|---:|---:|---:|---:|---:|---:|
| P3-a | 447.51 | 484.29 | +8.2% | 375.59 | 1.191 | 1.289 |
| P3-b | 448.07 | 481.84 | +7.5% | 372.47 | 1.203 | 1.294 |

两轮顺序对调（P3-a 先 base，P3-b 先 candidate），结论一致。

## 4. 生成代码

- 同构建 P3 ASC：base 76012 B，candidate 76116 B（+104 B）。
- candidate ASC sha256 `3770292…3a322d`，与 README 的 WSL 预验证值一致。
- diff 共 24 行：AIV0/AIV1 两套分支各 2 处，`vadd(vmuls(vrelu(xr), w))`
  改为 `vmula(acc, vrelu(xr), weight)`；每个 `j` 前新增
  `vdup(wb[qi,j])`。K L1 索引仍为 P3 `%3`、P2 `&1`，DMA/GEMM/Fixpipe
  与等待语句未变。

## 5. 全负 score 探针

- `signed_probe.py` 在 `p70_p2_n256_stage3` 上失败（exit 1）：
  断言 `indices < 1024` 不成立，结果含 1027、1926 等越界索引。
- 该 fixture 首行 1024 个可见 key、全负分，预期选 1 个 `-1` 与 511 个 `-2`；
  实际发生已知漏选/越界，属既有问题，p75 未触及选择器。
- 首个坏结果与完整错误见 `raw/P3-signed.log`。

## 6. 判读

- 单条 `vmula` 替换在 P3 上稳定变慢约 7.5–8.2%，且两轮顺序对调后一致，
  不是测量噪声。
- 额外 `vdup` 权重广播与 FMA 的舍入/调度差异是本次唯一改动；
  生成代码其余部分完全一致，说明回退来自该归约改写本身。
- `p70_p2_n256_stage3` 继续作为当前最优；新构建性能比仍为
  P3 约 0.889、P2 约 0.907（同环 paired-CANN）。

## 7. 产物

- `runs/p75-develop/raw/`：`build.log`、P3-a/P3-b、两版 P3 ASC、
  lowering 日志、`sources.sha256`、`P3-signed.log`
- `runs/p75-develop/sources/`：`p70_p2_n256_stage3.py`、`p75_vmula.py`
- `RESULT.md`、`summary.json`
