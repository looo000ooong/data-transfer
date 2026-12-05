# p89 RESULT

## 结论

- 完整入口 `indexer_fwd_v41.py` 把标准 P3 接到 p88 实卡修正版，
  P4/P5 走已晋升的 p82/p83，其余走 p80。
- **八例精度全过**：P1–P8 correctness 均 pass；P3 动态长度、负分数、
  近分、并列、大桶、跨桶全部通过。
- **P3 稳定提速**：
  - 轮 a：current 396.35，p88 375.50（**−5.26%**），CANN 363.41；
  - 轮 b：current 395.74，p88 374.36（**−5.40%**），CANN 364.26。
- **其他用例无超过噪声的回退**：p50 差 +0.1–0.35 µs（P1 +0.6%、
  P2 +0.06%、P4 +1.2%、P5 +1.8%、P6 +0.8%、P7 +0.9%、P8 +0.8%），
  小于同一 baseline 的跨轮波动（P5 15.02↔15.66 µs，0.64 µs）。
- **晋升 p88**：P3 当前最优改为 p88 实卡修正版，经 p89 入口分发。
  P5 仍为 p83、P4 为 p82、其余为 p80。
- CANN 冷态约 363–364 µs，p88 约 375 µs，仍落后约 3%；CANN 继续作为
  八例目标的同轮对照。

## 八例回归（p50，µs）

| case | current | p88_integrated | 差 | CANN |
|---|---:|---:|---:|---:|
| P1 | 15.09 | 15.18 | +0.60% | 20.01 |
| P2 | 202.13 | 202.25 | +0.06% | 216.75 |
| P3-a | 396.35 | **375.50** | **−5.26%** | 363.41 |
| P3-b | 395.74 | **374.36** | **−5.40%** | 364.26 |
| P4 | 15.49 | 15.67 | +1.17% | 16.90 |
| P5 | 15.07 | 15.35 | +1.82% | 17.13 |
| P6 | 18.71 | 18.85 | +0.79% | 18.62 |
| P7 | 18.57 | 18.73 | +0.88% | 18.80 |
| P8 | 18.55 | 18.71 | +0.83% | 18.47 |

- 反序复测：P4 +1.06%、P5 +1.91%、P1 +0.79%，方向一致但幅度均在
  0.1–0.3 µs。
- 同一 baseline 跨轮：P5 current 15.02–15.66 µs，波动 0.64 µs，
  大于上述差值；不构成可复现回退。

## 合并入口对照

为确认回退来自入口包装而非 p88，另做了一个合并入口
`p89_entry.py`：把 P3→p88 分支直接放进 p83 的 dispatch，只保留一层。

| case | current | merged | 差 |
|---|---:|---:|---:|
| P3 | 396.05 | 375.41 | **−5.21%** |
| P1 | 15.09 | 15.16 | +0.46% |
| P2 | 201.06 | 201.56 | +0.25% |
| P4 | 15.17 | 15.43 | +1.75% |
| P5 | 15.02 | 15.23 | +1.37% |
| P6 | 18.57 | 18.67 | +0.53% |
| P7 | 18.55 | 18.79 | +1.30% |
| P8 | 18.55 | 18.64 | +0.48% |

- 合并入口与提供入口的差值同量级，说明 0.1–0.35 µs 主要来自测量
  波动与入口检查，不是 p88 kernel 本身。
- P5 分支已确认命中 p83 原路径（同一 kernel），差值不超过跨轮噪声。

## 精度

- `P3-a.log` / `P3-b.log`：current、p88_integrated `correctness: pass`。
- `P3-edge.log`：initial、in_place_update pass。
- `P3-signed.log`：有符号、全零、近并列、边界 pass。
- `P3-bucket.log`：CPU 桶参考与设备端大桶/并列/跨桶 pass。
- `P1.log`–`P8.log`：全部 correctness pass。

## 生成代码

| 项 | SHA256 |
|---|---|
| `indexer_fwd_v41.py` | `4b7307be9c8b9ef2c0c8dfbcc39f29109e66e6135e11ff05b850906554956141` |
| `p88_hist_quota.py` | `d3d6cafa8f1ba18e8af15f56808e1fe08581192389cb88c4742f7c3243974666` |
| `P3-p88_hist_quota.asc` | `6cde696c56f220c49f7c638ee220c957c1e508983b334e4ca7a4e239a65933f7` |

- 生成器与 `runs/p88-develop/sources/p88_hist_quota.py` 逐字节一致
  （run.sh 的 `cmp` 通过）。

## 当前最优

- P3：`p88_hist_quota`（经 `runs/p89-develop/sources/indexer_fwd_v41.py`）
- P5：`p83_decode.py`
- P4：`p82_decode.py`
- 其余：`p80_live_qresident.py`

## 证据

- `raw/environment.log`、`raw/P3-lower.log`、`raw/asc.sha256`、
  `raw/sources.sha256`
- `raw/P3-a.log`、`raw/P3-b.log`、`raw/P3-edge.log`、
  `raw/P3-signed.log`、`raw/P3-bucket.log`
- `raw/P1.log`–`raw/P8.log`、`raw/P1-rev.log`、`raw/P4-rev.log`、
  `raw/P5-rev.log`
- `raw/merged2-*.log`
- `raw/P3-p88_hist_quota.asc`
- `sources/indexer_fwd_v41.py`、`sources/p89_entry.py`
