# p83 RESULT

## 结论

- 候选 `p83_decode.py` 把 P4 验证过的单提交拓扑迁到 P5（16 行、2048 keys、
  top-512）：128 个 N256 tile 连续分给 28 个 mixed block，每块 4–5 tile，
  Q 在同行 tile 间驻 L0A；BF16 K 单 64 KiB L0B 槽；两个 AIV 各写半 tile
  到 128 KiB FP32 工作区，全体到达后由 16 个 AIV 各读一行做精确 FP32 top-k。
- **P5 public 提速约 18.2%**：
  - 轮 a：17.78 → **14.55 µs**；轮 b：17.72 → **14.49 µs**。
  - 同环 CANN 16.40 / 17.05，CANN/ours = **1.128 / 1.177**。
- **仍慢于 prepared 约 2.5%**：p80_prepared 14.19 / 14.11 µs。
- **精度全过**：独立参考、16 行不同长度、原地反转、负分数、全等分数、
  BF16 舍入碰撞、跨 batch 行隔离、输出持有。
- **八例回归全过**：P1–P8 correctness 均 pass；非 P5 路径委托 p82/p80。
- **P3 复测仍差约 9%**：p83/p82 约 396.5 µs，CANN 363.7 / 364.8 µs；
  两轮一致，下一轮应优先追 P3。
- **P4 复测稳定**：p83 委托 p82，约 14.8–15.0 µs，prepared 14.0–14.3，
  CANN 16.9–17.5；p82 回归中 12.43 µs 的 CANN 异常未重现。
- **ASC 检查通过**：SHA256 `6b7eed7e…c6a99b1` 与 README 一致。
- **晋升**：P5 公共入口改用 `p83_decode.py`；P4 仍 `p82_decode.py`，
  其余形状仍 `p80_live_qresident`。

## P5 计时（µs，p50，20 次/样本，16 轮）

| 变体 | 轮 a | 轮 b | 全量轮 a |
|---|---:|---:|---:|
| `p82_public` | 17.78 | 17.72 | 17.76 |
| **`p83_public`** | **14.55** | **14.49** | **14.50** |
| `p80_prepared` | 14.19 | 14.11 | 14.19 |
| CANN | 16.40 | 17.05 | 16.73 |

- p83 vs p82：−18.19% / −18.24%。
- CANN/p83：1.128 / 1.177。
- p83 vs prepared：+2.52% / +2.71%（prepared 更快）。

## P3 复测（µs，p50）

| 设备/轮 | p82_public | p83_public | CANN | 差距 |
|---|---:|---:|---:|---:|
| 设备 6 / a | 396.59 | 397.09 | 363.73 | +9.2% |
| 设备 7 / b | 396.04 | 396.49 | 364.81 | +8.7% |

- 两轮一致，P3 仍落后 CANN 约 9%。

## P4 复测（µs，p50）

| 设备/轮 | p82_public | p83_public | p80_prepared | CANN |
|---|---:|---:|---:|---:|
| 设备 4 / a | 14.93 | 15.01 | 14.33 | 17.52 |
| 设备 4 / b | 14.73 | 14.83 | 14.03 | 16.88 |
| 设备 6 / a | 15.40 | 15.45 | 15.19 | 17.22 |
| 设备 6 / b | 14.92 | 15.00 | 14.09 | 17.26 |

- p83 在 P4 委托 p82，两者一致；12.43 µs 的 CANN 异常未重现。

## 八例回归（p50，µs）

| case | p82_public | p83_public | CANN |
|---|---:|---:|---:|
| P1 | 15.08 | 15.22 | 17.75 |
| P2 | 201.14 | 201.70 | 216.81 |
| P6 | 18.64 | 18.79 | 18.62 |
| P7 | 18.63 | 18.88 | 18.51 |
| P8 | 18.65 | 18.79 | 18.58 |

- 所有 correctness pass；非 P5 形状委托 p82/p80，差异 <2%。

## 生成代码

- P5 ASC SHA256：`6b7eed7e1e569281192d7b54d1f53a34d5dee48c43baa1ebb3a800153c6a99b1`，
  与 README 预验证一致。
- 64 KiB L0B 单槽；写回、全体到达、等待、读回顺序已检查。
- lowering 的非仿射多缓冲告警保留在 `P5-lower.log`。

## 当前最优

- P5：`p83_decode.py`（`runs/p83-develop/sources/p83_decode.py`）
- P4：`p82_decode.py`（`runs/p82-develop/sources/p82_decode.py`）
- 其余：`p80_live_qresident`（`runs/p80-develop/sources/p80_live_qresident.py`）
- 若调用方可预绑定输入，P5 的 `prepare_short_decode` 仍快约 2.5%。

## 证据

- `raw/P5.asc`、`raw/asc.sha256`、`raw/P5-lower.log`
- `raw/P5-a.log`、`raw/P5-b.log`、`raw/P3-a.log`、`raw/P4-a/b.log`
- `raw/full-P1.log`…`raw/full-P8.log`（含 P3/P4/P5 两轮）
- `sources/p83_decode.py`、`measure.py`、`lower.py`
