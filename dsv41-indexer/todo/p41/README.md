# p41 Q 搬运修复和 M-split 验证

从 [p40 B_fix](../../runs/p40-develop/sources/B_fix.py) 生成五个完整模块。八例都用独立参考校验并记录候选和 CANN 的耗时。每例都指定一条有实际代码变化的优化路径。

| 用例 | 对照与候选 | 本轮重点 |
|---|---|---|
| P1 | 原版复现、`q_flat`、`short_identity` | 修复奇数行。恒等输出已经根据长度填充尾部，跳过前置 UB mask，比较短 prefill 的端到端。 |
| P2 | `q_flat`、`m_split_gm` | 单 batch 长 prefill 的 Fixpipe 及跨 AIV GM 交接 |
| P3 | `q_flat`、`m_split_gm` | 多 batch 长 prefill 的行映射、精度和同轮耗时 |
| P4 | 原版、`q_flat`、`scatter_indices` | 短 K 单 batch decode 的索引转换与固定开销 |
| P5 | 原版、`q_flat`、`scatter_indices` | 16 batch decode 的行分配和索引转换 |
| P6 | 原版、`q_flat`、`scatter_indices` | 长 K decode，分别看 P50/P90 和原始样本 |
| P7 | 原版、`q_flat`、`scatter_indices` | 长 K source 的选择耗时 |
| P8 | 原版、`q_flat`、`scatter_indices` | 长 K consumer 的选择耗时 |

## Linux 运行

在仓根执行。每例日志单独保存，结果逐例汇总。

```bash
source /home/w00933195/env.sh
export ASCEND_RT_VISIBLE_DEVICES=3
cd dsv41-indexer/todo/p41
OUT=$(mktemp -d /tmp/indexer-p41.XXXXXX)
export TILELANG_CACHE_DIR="$OUT/cache"
python build.py "$OUT/sources"
python ../p40/validate.py "$OUT/sources" P1 original >"$OUT/P1-original.log" 2>&1
for i in 1 2 3 4 5 6 7 8; do
    case "$i" in
        2|3) python ../p40/validate.py "$OUT/sources" "P$i" q_flat m_split_gm >"$OUT/P$i.log" 2>&1 ;;
        1) python ../p40/validate.py "$OUT/sources" P1 q_flat short_identity >"$OUT/P1.log" 2>&1 ;;
        *) python ../p40/validate.py "$OUT/sources" "P$i" original q_flat scatter_indices >"$OUT/P$i.log" 2>&1 ;;
    esac
done
```

## 1 Q 搬运

`q_flat` 把大 score kernel 的 Q 参数和调用改回二维，两个 query 共 64 个 head 按连续内存搬入 L1。验证器在 P1–P3 上额外检查 `q_flat` 的 dense score，覆盖多 batch 和大 score 的奇数行。P1 如仍失败，造相邻两条 Q 内容明显不同的最小输入，比较三维和二维 lowering 的 DMA 元素数、第二个 query 的 L1 起点，以及两条 score 写回地址。

## 2 M-split 和 GM 中转

`m_split_gm` 复用四条 query 一组、512 列 tile、causal 剪枝和原有同步。Fixpipe 目标由 `[64,256]` 改为 `[32,512]`，每个 AIV 读取对应 query 的权重，写自己的整行。先做 P2/P3 与 `q_flat` 的独立参考和 NaN scratch 检查，再比较同轮墙钟。生成代码重点核对 Fixpipe 的 `dual_dst_ctl=0b01`、权重与 query 的映射、两侧的写回地址。保留上板失败的完整日志。

确认两侧各自读写整行后，单独试移除 AIV 对同步并重复污染检查。再实现 UB 版本，每个 AIV 暂存两条归约后的完整 score 行，在本地做 top-k。P2/P3 每 AIV 两行合计约 16 KiB，检查与 L0C→UB、归约、top-k 缓冲同时存活时的占用。上述三次改动分别计时，便于归因。

## 3 Decode 索引写回

`scatter_indices` 基于 `q_flat`，用 p38 实测过的 int32 scatter 替换独立 top-k 的浮点索引中转和末尾转换。P4–P8 在同一批输入上逐例比较原版和候选。若 P4/P5 端到端持平，记录 score 和 top-k 的各自耗时以定位固定开销。P6–P8 同时保留三个独立结果，便于辨认时延波动。

## 回传

- P1–P8 各自一行，含正确性、变体和执行路径、CANN 耗时、本方 P50/P90、回归或提速。另附 P1 原版与 Q 搬运候选逐行对照、P2/P3 dense score 独立对照。
- M-split 的实际源码、生成代码、P2/P3 同轮样本、Fixpipe、Cube、AIV Vec、MTE2/MTE3 和峰值 UB 用量。若动态采集不可用，保留实际编译产物和板上计时即可。
- 记录 TileLang commit、设备号、执行命令。候选编译失败时附首个完整错误和失败前可用的 IR。
