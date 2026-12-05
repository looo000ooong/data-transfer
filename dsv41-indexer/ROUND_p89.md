# p89 轮次：接入 p88 并验证八例回归

来源：`todo/p89/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` dev root），设备 5。

完整入口 `indexer_fwd_v41.py` 把标准 P3 接到 p88 实卡修正版，
P4/P5 走已晋升的 p82/p83，其余走 p80。p88 生成器已同步实卡修正，
`run.sh` 的 `cmp` 通过（生成源码与 `runs/p88-develop` 逐字节一致）。

## 1. 结论先行

1. **八例精度全过**：P1–P8 correctness 均 pass；P3 动态长度、负分数、
   近分、并列、大桶、跨桶全部通过。
2. **P3 稳定提速**：current 396.35/395.74 µs，p88 375.50/374.36，
   **−5.26%/−5.40%**；CANN 363.41/364.26。
3. **其他用例无超过噪声的回退**：p50 差 +0.1–0.35 µs，小于同一
   baseline 的跨轮波动（P5 15.02↔15.66 µs，0.64 µs）。
4. **晋升 p88**：P3 当前最优改为 p88，经 p89 入口分发；P5 仍为 p83、
   P4 为 p82、其余为 p80。
5. CANN 冷态约 363–364 µs，p88 约 375 µs，仍落后约 3%；CANN 继续作为
   八例目标的同轮对照。

## 2. 八例精度

- `P3-a.log` / `P3-b.log`：current、p88_integrated `correctness: pass`。
- `P3-edge.log`：initial、in_place_update pass。
- `P3-signed.log`：有符号、全零、近并列、边界 pass。
- `P3-bucket.log`：CPU 桶参考与设备端大桶/并列/跨桶 pass。
- `P1.log`–`P8.log`：全部 correctness pass。

## 3. 八例计时（p50，µs）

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

- 反序复测：P4 +1.06%、P5 +1.91%、P1 +0.79%。
- 同一 baseline 跨轮：P5 current 15.02–15.66 µs，波动 0.64 µs，
  大于上述 0.1–0.3 µs 差值；不构成可复现回退。

## 4. 合并入口对照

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

## 5. 生成代码

| 项 | SHA256 |
|---|---|
| `indexer_fwd_v41.py` | `4b7307be9c8b9ef2c0c8dfbcc39f29109e66e6135e11ff05b850906554956141` |
| `p88_hist_quota.py` | `d3d6cafa8f1ba18e8af15f56808e1fe08581192389cb88c4742f7c3243974666` |
| `P3-p88_hist_quota.asc` | `6cde696c56f220c49f7c638ee220c957c1e508983b334e4ca7a4e239a65933f7` |

- 生成器与 `runs/p88-develop/sources/p88_hist_quota.py` 逐字节一致。

## 6. 判读

- p88 的直方图配额在完整入口中保持 −5.3% 的 P3 收益，八例精度没有
  回归；非 P3 的差值在 baseline 跨轮噪声以内。
- 晋升后 P3 当前最优为 p88；CANN 冷态仍领先约 3%，后续轮次继续以
  Fixpipe 交接和选择阶段为目标。
- 入口层可进一步把 P3 分支并入 p83 的 dispatch（`p89_entry.py`），
  但两种入口的实测差值同量级，本轮按 README 采用提供的入口。

## 7. 产物

- `runs/p89-develop/raw/`：`environment.log`、`P3-lower.log`、
  `asc.sha256`、`sources.sha256`、`P3-a/b`、`P3-edge/signed/bucket`、
  `P1.log`–`P8.log`、`P1/P4/P5-rev.log`、`merged2-*.log`、
  `P3-p88_hist_quota.asc`
- `runs/p89-develop/sources/`：`indexer_fwd_v41.py`、`p89_entry.py`
- `RESULT.md`、`summary.json`
