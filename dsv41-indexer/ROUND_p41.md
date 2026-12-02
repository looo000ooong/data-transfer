# p41 轮次：Q 搬运修复与 M-split 验证

来源：`todo/p41/README.md`（用户提供），从 `runs/p40-develop/sources/B_fix.py` 生成
5 个完整模块。工作机：162，`ASCEND_RT_VISIBLE_DEVICES=3`（M-split 扩展用 4），
TileLang `f31c019d`。

## 1. 结论先行

1. **`q_flat` 修复了 P1 的奇数行 bug**：P1 dense score 独立参考通过
   （max_abs 4.6e-5），topk 通过；原版 P1 仍复现奇数行全 0。
2. **`m_split_gm` 是真实收益**：P2 279.40→258.77 µs（−7.4%）、
   P3 553.93→518.17 µs（−6.4%），正确性 + 3 次 NaN 污染 scratch 全过。
3. **AIV 对屏障可移除**：m_split 后每个 AIV 读写自己的整行，`nosync` 版本
   污染检查仍全过，P2 −0.9%、P3 −0.8%。
4. **UB 版本进一步提速**：每个 AIV 在 UB 暂存两条完整 score 行，去掉 GM 往返；
   P2 237.02 µs（对 gm −8.4%）、P3 457.97 µs（−11.6%）；
   对 `q_flat` 分别是 −15.2% / −17.3%；对 CANN 为 1.087x / 1.166x。
5. **`scatter_indices` 在 P4–P8 基本中性**（−1.7%～+0.7%）。
6. **`p40/validate.py` 有一个阻塞 bug**：`mods["B_fix"]` 在 p41 的变体集合里
   不存在，README 的原命令会先 `KeyError: B_fix`。用一行 shim
   （`mods[names[0]]`）后继续；见 §7。

## 2. P1：原版 vs q_flat 逐行对照

P1 = `(B=1, S=512, C=512, ratio=2)` → `n=256`。可见列上的最大误差：

| row | vis | expected[0] | original[0] | q_flat[0] | maxdiff vis original / q_flat |
|---|---|---|---|---|---|
| 0 | 0 | 66.2729 | 66.2728 | 66.2728 | 0.00e+00 / 0.00e+00 |
| 1 | 1 | 38.6737 | **0.0000** | 38.6737 | 3.87e+01 / 3.81e-06 |
| 2 | 1 | 114.3729 | 114.3728 | 114.3728 | 7.63e-06 / 7.63e-06 |
| 3 | 2 | 53.4712 | **0.0000** | 53.4712 | 1.04e+02 / 3.81e-06 |
| 4 | 2 | 59.9108 | 59.9108 | 59.9108 | 1.14e-05 / 1.14e-05 |
| 5 | 3 | 94.6698 | **0.0000** | 94.6698 | 9.47e+01 / 7.63e-06 |
| 6 | 3 | 66.4707 | 66.4707 | 66.4707 | 7.63e-06 / 7.63e-06 |
| 7 | 4 | 65.0603 | **0.0000** | 65.0603 | 9.14e+01 / 7.63e-06 |

- 原版：奇数行 0，偶数行正确（p37/p38/p40 的同一 bug）。
- `q_flat`：所有行 ≤ 1.14e-5；P1 dense 独立参考 `dense_max_abs = 4.58e-5`。
- P1 计时：`q_flat` 25.73、`short_identity` 25.79 µs，CANN 21.48 µs。

## 3. P2/P3：q_flat 与 m_split_gm

- `q_flat` 的 dense score 独立参考：
  P2 `dense_max_abs = 6.10e-5`、P3 `6.10e-5`，均 pass。
- `m_split_gm` 的 topk 正确性 pass，且 3 次 NaN 污染 scratch 全过。

| case | q_flat | m_split_gm | 变化 | CANN |
|---|---|---|---|---|
| P2 p50 | 279.40 µs | 258.77 µs | −7.4% | 218.68 µs |
| P3 p50 | 553.93 µs | 518.17 µs | −6.4% | 400.73 µs |

## 4. M-split 生成代码核对

`generated/m_split_gm.kernel.asc`：

- Fixpipe：`asc_copy_l0c2ub(..., 512, 64, 512, 64, 0, asc_dual_dst_mode(1), ...)`，
  即 `dual_dst_ctl = 0b01`，按 M 切成两半；两个目标 UB 偏移 `0` 与 `16384`。
- 权重：`w[base + sid*32]` 与 `w[base + sid*32 + 64]`，每个 AIV 读自己
  query 的 32 个 head 权重。
- score 写回：`o[base + sid*2048 + kt*512]`，2048 B = 512 个 float；
  `sid*2048` 是行偏移 → **每个 AIV 写自己的整行**。
- topk 读回：`o[base + rnd*4096 + sid*2048]`，8192 B = 2048 个 float；
  **每个 AIV 读自己的整行**。
- 因此写者和读者都是同一个 AIV，AIV0/AIV1 之间没有 `o` 的依赖。

## 5. M-split 三次改动归因

同一轮、同一批输入、同一进程内交替计时（p50，10 次/样本 × 6 样本）：

| variant | P2 | P3 | 说明 |
|---|---|---|---|
| `m_split_gm` | 258.77 µs | 518.17 µs | M-split + GM scratch + AIV 对屏障 |
| `m_split_gm_nosync` | 256.45 µs | 514.10 µs | 移除 AIV 对屏障（−0.9% / −0.8%） |
| `m_split_ub` | **237.02 µs** | **457.97 µs** | 每 AIV 在 UB 暂存 2 条完整行，去掉 GM 往返 |

- 三者 correctness + 3 次 NaN 污染 scratch 全过。
- `m_split_ub` 对 `m_split_gm`：P2 −8.4%、P3 −11.6%；对 `q_flat`：−15.2% / −17.3%。
- `m_split_ub` 对 CANN：P2 1.087x、P3 1.166x（CANN 218.03 / 392.93 µs）。

## 6. UB 版本实现与占用

- `a_ub` 由 `(1, n)` 改为 `(gpt, n)`：每 AIV 暂存 2 条完整 score 行，
  P2/P3 为 2×2048×4 B = 16 KiB（原 8 KiB，+8 KiB）。
- epilogue 直接 `vsts` 到 `a_ub[roff // qg, kt*blk_n + c*VL]`，不再写 `ob`/GM；
  topk 直接从 `a_ub[rnd, ...]` 读取，删除 `o` 的 GM 往返。
- `ob0/ob1` 变为未使用；`o` 参数保留以兼容 API，但不再读写。
- 生成代码中已无 `asc_copy_ub2gm_align(o[...])` / `asc_copy_gm2ub_align(o[...])`，
  只剩 `w` 与 `cl_pack` 的 GM 访问。
- 峰值 UB 用量未在编译产物中直接暴露（host 侧无字段）；实际编译通过并上板运行。
  相对 gm 版本的净增约 +8 KiB（a_ub 翻倍，ob 不再使用）。

## 7. 验证器问题与执行命令

README 的原命令会先失败：

```
File ".../todo/p40/validate.py", line 28, in main
    sys.modules["indexer_fwd_v41"] = mods["B_fix"]
KeyError: B_fix
```

p41 的 sources 只有 `original/q_flat/m_split_gm/scatter_indices/short_identity`
（以及本轮扩展的 `m_split_gm_nosync/m_split_ub`），没有 `B_fix`。
用一行 shim 后继续：

```python
src = p.read_text().replace("mods[\"B_fix\"]", "mods[names[0]]")
```

其余命令按 README：

```bash
source /home/w00933195/env.sh
export ASCEND_RT_VISIBLE_DEVICES=3
export TILELANG_CACHE_DIR=/tmp/indexer-p41/cache
python build.py /tmp/indexer-p41/sources
python /tmp/p41_validate.py /tmp/indexer-p41/sources P1 q_flat short_identity
python /tmp/p41_validate.py /tmp/indexer-p41/sources P2 q_flat m_split_gm
python /tmp/p41_validate.py /tmp/indexer-p41/sources P3 q_flat m_split_gm
for i in 4 5 6 7 8; do
  python /tmp/p41_validate.py /tmp/indexer-p41/sources P$i original q_flat scatter_indices
done
```

## 8. P4–P8（decode / source / consumer）

| case | original | q_flat | scatter_indices | CANN |
|---|---|---|---|---|
| P4 | 41.92 | 41.84 | 42.14 | 13.27 |
| P5 | 44.84 | 43.92 | 44.43 | 15.16 |
| P6 | 30.18 | 30.38 | 29.66 | 20.18 |
| P7 | 22.60 | 22.41 | 22.50 | 22.83 |
| P8 | 22.60 | 22.58 | 22.60 | 20.90 |

- 全部 correctness pass。
- `scatter_indices` 相对 original：P4 +0.5%、P5 −0.9%、P6 −1.7%、P7 −0.5%、P8 0.0%；
  在 decode 固定开销下基本中性。
- P4/P5 端到端仍明显高于 CANN（3.2x / 2.9x），固定开销与 launch 仍是主因。

## 9. 证据与下一步

- 证据：`runs/p41-develop/`（`sources/` 7 个模块、`raw/P1–P8` 与 M-split 日志、
  `raw/P1_rows.txt`、`generated/{m_split_gm,m_split_ub}.kernel.asc`）。
- 下一步：
  1. 把 `q_flat` 合入交付（修 P1 奇数行），并用 CPU 参考重跑 P1–P8。
  2. 把 `m_split_ub` 作为 P2/P3 融合路径候选；评估 UB 占用与更多 shape 的适配。
  3. `scatter_indices` 收益有限，可暂缓；decode 固定开销另开一轮。
