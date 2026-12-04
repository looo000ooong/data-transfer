# p81 轮次：短 decode 调用开销与 PR33 迁移诊断

来源：`todo/p81/README.md`（用户提供）。基线 `p80_live_qresident`，使用
`/home/w00933195/tilelang` 干净构建 `f31c019d`（`PYTHONPATH` dev root），
设备 4。PR33 固定 `7fbf0b3`。

## 1. 结论先行

1. **prepared 绑定是原接口最直接可兑现的收益**：
   - P4 18.07 → **15.32 µs（−15.2%）**，CANN 16.48，CANN/ours 1.076；
   - P5 17.86 → **14.33 µs（−19.8%）**，CANN 16.34，CANN/ours 1.140；
   - 正确性、输出所有权、live lengths 全过。
   - 前提是调用方复用同一组输入存储。
2. **PR33 decode 在 P4 是启动开销主导**：三版都约 7.1 µs，task 仅
   4.0–4.7 µs，dtype 无差异。
3. **P5 才体现 dtype 差异**：fp8_native 7.85、fp8_tile256 7.50、
   bf16_tile256 9.61 µs；BF16 慢 22.5%/28.2%。
4. **PMU**：P5 BF16 的 MTE2、Fixpipe、GM→L1 均约翻倍；Cube 只占
   10–11%，decode 由搬运/Fixpipe 主导。
5. 三版 PR33 精度均 pass（合法索引 + BF16 排名）。
6. **不晋升**：PR33 接口只返回索引、按 BF16 排名，与 p80 的 FP32 分数
   输出不同；本轮为诊断，当前最优仍为 `p80_live_qresident`。

## 2. 原接口 P4/P5（p59 脚本，20 次/样本）

| case | public | prepared | CANN | prepared vs public |
|---|---:|---:|---:|---:|
| P4 | 18.07 | **15.32** | 16.48 | −15.2% |
| P5 | 17.86 | **14.33** | 16.34 | −19.8% |

- `prepared` 的 `correctness`、`output_ownership`、`live_lengths` 均 pass。
- 该路径把 q/k/weights/输出在首次调用时绑定，后续只提交 kernel；若调用方
  每步换缓冲，需重新绑定，收益会缩小。

## 3. PR33 decode（10 次/样本，6 轮交错）

| case | fp8_native | fp8_tile256 | bf16_tile256 |
|---|---:|---:|---:|
| P4（batch1，8 blocks） | 7.12 | 7.11 | 7.10 |
| P5（batch16，28 blocks） | 7.85 | 7.50 | 9.61 |

- P4 三版相同：batch=1 只有 8 个 block，固定开销/启动主导。
- P5 BF16 相对 fp8_native +22.5%、相对 fp8_tile256 +28.2%。
- 三版 precision 均 pass。

## 4. PMU（`main_kernel`）

| case | 变体 | task µs | blocks | Cube (占比) | Fixpipe (占比) | MTE2 (占比) | GM→L1 |
|---|---|---:|---:|---:|---:|---:|---:|
| P4 | fp8_native | 4.02 | 8 | 0.078 (4.6%) | 1.029 (61.1%) | 0.736 (43.7%) | 36 KB |
| P4 | bf16_tile256 | 4.66 | 8 | 0.155 (7.5%) | 1.405 (67.8%) | 0.978 (47.1%) | 72 KB |
| P5 | fp8_native | 7.61 | 28 | 0.310 (10.0%) | 1.433 (46.3%) | 1.919 (62.0%) | 132 KB |
| P5 | bf16_tile256 | 10.24 | 28 | 0.621 (11.2%) | 3.760 (67.8%) | 3.997 (72.1%) | 264 KB |

- decode 的 Cube 占比很低，Fixpipe/MTE2 是主项。
- BF16 使 MTE2、Fixpipe、GM→L1 约翻倍，P5 task duration +35%。

## 5. 生成代码

| case | 变体 | SHA256 |
|---|---|---|
| P4 | fp8_native | `b26d52975f126be6177559b9a2d9ad75118b6bab083898802b4d0d99f1010f7c` |
| P4 | fp8_tile256 | `e4f757ac73fc16333f1238f4e6b5ee52fcadee37e761e62cf44643747486b339` |
| P4 | bf16_tile256 | `5845605cfc9f0bb2233a2bff96c21e44878640892d6cb99f7ce2e9066e9f5615` |
| P5 | fp8_native | `d94ae2c5f4f42eb078a62e8fd3d9f6f196aa232bca4e71c7930b0d866b0bdcc9` |
| P5 | fp8_tile256 | `7c08f7364cfd373cc8dbb4ba57cacbde77758d505bcf400f9f87818f270becf5` |
| P5 | bf16_tile256 | `c64ba7cec32a165c28af2dccdfeb7cb14fd2279298aef37b7fd37d682c5ba9d0` |

- BF16 的 N256×K128 单槽已占 64 KiB，dtype 配对两版都用单 K L0B 槽。
- P5 的非仿射缓冲版本告警保留在 `lower.log`。

## 6. 判读

- 原接口的 short decode 差距主要来自调用绑定，而不是 kernel 本身；prepared
  在 P4/P5 都已反超 CANN，值得评估调用方能否复用输入存储。
- PR33 融合单提交 + 16 位排序键把 decode 压到 7–10 µs，但接口语义不同；
  若后续迁移，需要恢复 FP32 排名/分数、有效长度与 padding，并做 P1–P8
  回归。
- 本轮不晋升。

## 7. 产物

- `runs/p81-develop/raw/`：`environment.log`、`run.log`、P4/P5 public 日志、
  `P4/`、`P5/` 的 lower/paired、三版 ASC、PMU CSV 与 `*-pmu.log`
- `runs/p81-develop/sources/`：`decode_*_one_l0b.py` 控制版源码
- `RESULT.md`、`summary.json`
