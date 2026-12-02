# p49 轮次：实时 lengths 移植到长 prefill

来源：`todo/p49/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4`（设备 4 中途出现 507035，部分复测用 5）。

## 1. 结论先行

1. **`p48_control` 通过 P1–P8 独立精度。**
2. **`p49_live_lengths` 与 `p49_mask_guard` 在 P2/P3 失败**：
   - `AssertionError: invalid index row=1063`（P2）、`row=563`（P3）；
   - 失败行是奇数行，`p48_control` 同轮通过。
   - P1、P4–P8 均通过（它们走各自的入口，不受融合核改动影响）。
3. **根因**：融合选择器不是「每个 AIV 读自己那一行」的 M-split 行所有权。
   `T.dual_copy(cl[row:row+qg], length_pair)`（qg=2）把 `cl[row]` 给 AIV0、
   `cl[row+1]` 给 AIV1，但选择器两路需要同一行的长度（或行基址不同），
   于是奇数行用错长度。
   - 试过 `T.copy(cl[row:row+1], length_pair)`（两路同值）仍失败；
   - `T.dual_copy` 要求 2:1 extent，单 int 无法直接广播。
4. **P1 三变体均正常**：14.43 / 14.49 / 14.51 µs，CANN 20.11，
   性能比约 1.39–1.40。
5. **P4–P8 三变体基本一致**：P4 21.29–21.33、P5 23.49–23.59、
   P6 22.10–22.11、P7 21.72–21.90、P8 21.91–22.05 µs。
6. **P3 InstrTimeline 本轮未采**（设备中途 507035，优先保住正确性结论）。

## 2. P1（三变体）

| 变体 | p50 (µs) | CANN (µs) | 性能比 |
|---|---|---|---|
| p48_control | 14.43 | 20.11 | 1.39 |
| p49_live_lengths | 14.49 | 20.11 | 1.39 |
| p49_mask_guard | 14.51 | 20.11 | 1.39 |

- 三者精度均 pass；P1 走专用恒等入口，不被 P2/P3 融合核改动影响。

## 3. P2/P3 失败

| case | p48_control | p49_live_lengths | p49_mask_guard |
|---|---|---|---|
| P2 | pass | **fail**（invalid index row=1063） | **fail**（row=1066） |
| P3 | pass | **fail**（invalid index row=563） | 未单独复测 |

- 失败发生在 `probe.check_topk` 的索引范围检查，奇数行越界。
- 尝试 1：`T.dual_copy(cl[row:row+qg], length_pair)`（build.py 原样）→ 奇数行错。
- 尝试 2：改为 `T.dual_copy(cl[row:row+1], length_pair)` →
  `dual_copy` 报 `src [1] vs dst [1]` 无法推断 2:1 切分。
- 尝试 3：改为 `T.copy(cl[row:row+1], length_pair)` → 仍 `invalid index row=1`。
- 说明问题不只是「读哪一行」，而是选择器两路的行基址/列分片与 lengths 的
  对应关系。需要按融合核的实际 row ownership 重新映射，而不是照搬 P1 的
  每 AIV 一个 int32。

## 4. P4–P8（三变体，µs）

| case | p48_control | p49_live_lengths | p49_mask_guard | CANN |
|---|---|---|---|---|
| P4 | 21.33 | 21.31 | 21.29 | 23.28 |
| P5 | 23.50 | 23.49 | 23.59 | 24.01 |
| P6 | 22.10 | 22.11 | 22.11 | 20.17 |
| P7 | 21.90 | 21.81 | 21.72 | 21.95 |
| P8 | 22.05 | 21.91 | 22.05 | 18.90 |

- 三变体在 decode 路径上一致（改动只在 P2/P3 融合核）。
- 全部精度 pass。

## 5. 产物

- `runs/p49-develop/sources/`：p48_control.py、p49_live_lengths.py、
  p49_mask_guard.py、p49_instr.py、p49_live_fix.py
- `runs/p49-develop/raw/`：P1–P8 日志、mask_guard P2 复测、live_fix 尝试日志
