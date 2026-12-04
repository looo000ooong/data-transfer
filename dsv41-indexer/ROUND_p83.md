# p83 轮次：P5 单提交融合，复测 P3/P4

来源：`todo/p83/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` dev root），设备 4/6/7（507035 换卡）。
基线为 p82 晋升后的 P4 + p80 其余形状。

候选 `p83_decode.py`：P5（16 行、2048 keys、top-512）单次 mixed launch
完成 BF16 score + 精确 FP32 top-k。128 个 N256 tile 连续分给 28 个 block，
每块 4–5 tile，Q 在同行 tile 间驻 L0A；BF16 K 单 64 KiB L0B 槽；两个 AIV
各写半 tile 到 128 KiB FP32 工作区，全体到达后 16 个 AIV 各读一行做精确
FP32 radix 选择，输出升序索引、FP32 值和 `-1/-inf` padding。

## 1. 结论先行

1. **ASC 检查通过**：SHA256 `6b7eed7e…c6a99b1` 与 README 一致；单 64 KiB
   L0B 槽，写回/到达/等待/读回顺序正确。
2. **P5 public 提速 18.2%**：17.78/17.72 → **14.55/14.49 µs**。
3. **两轮均优于 CANN**：CANN 16.40/17.05，CANN/ours = **1.128/1.177**。
4. **仍慢于 prepared 约 2.5%**：p80_prepared 14.19/14.11 µs。
5. **精度全过**：独立参考、16 行不同长度、原地反转、负分数、全等分数、
   BF16 舍入碰撞、跨 batch 行隔离、输出持有。
6. **八例回归全过**：P1–P8 correctness 均 pass。
7. **P3 复测仍差约 9%**：396.5 vs CANN 363.7/364.8 µs，两轮一致。
8. **P4 复测稳定**：p83 委托 p82，约 14.8–15.0 µs；12.43 µs 的 CANN
   异常未重现。
9. **晋升**：P5 公共入口改用 `p83_decode.py`。

## 2. P5 精度

- `P5-a.log` / `P5-b.log`：
  `correctness/live_lengths/output_ownership/signed/ties/bf16_collision`
  全部 pass。
- 覆盖 16 行不同可见长度、原地反转、负分数、全等分数、BF16 舍入碰撞、
  跨 batch 行隔离与输出持有。

## 3. P5 计时（µs，p50，20 次/样本，16 轮）

| 变体 | 轮 a | 轮 b | 全量轮 a |
|---|---:|---:|---:|
| `p82_public` | 17.78 | 17.72 | 17.76 |
| **`p83_public`** | **14.55** | **14.49** | **14.50** |
| `p80_prepared` | 14.19 | 14.11 | 14.19 |
| CANN | 16.40 | 17.05 | 16.73 |

- p83 vs p82：−18.19% / −18.24%。
- CANN/p83：1.128 / 1.177。
- p83 vs prepared：+2.52% / +2.71%。

## 4. P3 复测（µs，p50）

| 设备/轮 | p82_public | p83_public | CANN | 差距 |
|---|---:|---:|---:|---:|
| 设备 6 / a | 396.59 | 397.09 | 363.73 | +9.2% |
| 设备 7 / b | 396.04 | 396.49 | 364.81 | +8.7% |

- 两轮一致，P3 仍落后 CANN 约 9%；按 README，下一轮优先追 P3。

## 5. P4 复测（µs，p50）

| 设备/轮 | p82_public | p83_public | p80_prepared | CANN |
|---|---:|---:|---:|---:|
| 设备 4 / a | 14.93 | 15.01 | 14.33 | 17.52 |
| 设备 4 / b | 14.73 | 14.83 | 14.03 | 16.88 |
| 设备 6 / a | 15.40 | 15.45 | 15.19 | 17.22 |
| 设备 6 / b | 14.92 | 15.00 | 14.09 | 17.26 |

- p83 在 P4 委托 p82，两者一致；p82 回归中的 12.43 µs CANN 异常未重现。

## 6. 八例回归（p50，µs）

| case | p82_public | p83_public | CANN |
|---|---:|---:|---:|
| P1 | 15.08 | 15.22 | 17.75 |
| P2 | 201.14 | 201.70 | 216.81 |
| P6 | 18.64 | 18.79 | 18.62 |
| P7 | 18.63 | 18.88 | 18.51 |
| P8 | 18.65 | 18.79 | 18.58 |

- 所有 correctness pass；非 P5 形状委托 p82/p80，差异 <2%。

## 7. 判读

- 单提交融合在 P5 同样成立：一次 launch 替代 score+topk 两次，公开入口
  反超 CANN 约 13–18%。
- prepared 仍快约 2.5%，说明剩余差距是输入绑定/分配，而非提交次数。
- P3 是当前唯一明显落后 CANN 的形状（约 9%），且两轮稳定，应作为下一轮
  首要目标。

## 8. 产物

- `runs/p83-develop/raw/`：`environment.log`、`run.log`、`P5.asc`、
  `asc.sha256`、`P5-lower.log`、P5/P3/P4 两轮日志、`full-P1..P8.log`
- `runs/p83-develop/sources/`：`p83_decode.py`、`measure.py`、`lower.py`
- `RESULT.md`、`summary.json`
