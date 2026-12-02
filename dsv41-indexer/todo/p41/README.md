# p41 Q 搬运修复和 M-split 验证

从 [p40 B_fix](../../runs/p40-develop/sources/B_fix.py) 生成三个完整模块。P1 回退到大 score kernel，独立参考发现其奇数行错误，先验证 Q 搬运。P2/P3 使用融合路径，下一项实验把累加结果改为按 query 行分给两个 AIV。

## Linux 运行

在仓根执行。每例日志单独保存，优先查看 P1 的正确性和 P2/P3 的原始计时。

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
        *) python ../p40/validate.py "$OUT/sources" "P$i" q_flat >"$OUT/P$i.log" 2>&1 ;;
    esac
done
```

## 1 Q 搬运

`q_flat` 把大 score kernel 的 Q 参数和调用改回二维，两个 query 共 64 个 head 按连续内存搬入 L1。验证器在 P1–P3 上额外检查 `q_flat` 的 dense score，覆盖多 batch 和大 score 的奇数行。P1 如仍失败，造相邻两条 Q 内容明显不同的最小输入，比较三维和二维 lowering 的 DMA 元素数、第二个 query 的 L1 起点，以及两条 score 写回地址。

## 2 M-split 和 GM 中转

`m_split_gm` 复用四条 query 一组、512 列 tile、causal 剪枝和原有同步。Fixpipe 目标由 `[64,256]` 改为 `[32,512]`，每个 AIV 读取对应 query 的权重，写自己的整行。先做 P2/P3 与 `q_flat` 的独立参考和 NaN scratch 检查，再比较同轮墙钟。生成代码重点核对 Fixpipe 的 `dual_dst_ctl=0b01`、权重与 query 的映射、两侧的写回地址。保留上板失败的完整日志。

确认两侧各自读写整行后，单独试移除 AIV 对同步并重复污染检查。再实现 UB 版本，每个 AIV 暂存两条归约后的完整 score 行，在本地做 top-k。P2/P3 每 AIV 两行合计约 16 KiB，检查与 L0C→UB、归约、top-k 缓冲同时存活时的占用。上述三次改动分别计时，便于归因。

## 回传

- P1 原版与 Q 搬运候选逐行对照，P2/P3 dense score 的独立对照，以及 P1–P8 的正确性与计时。
- M-split 的实际源码、生成代码、P2/P3 同轮样本、Fixpipe、Cube、AIV Vec、MTE2/MTE3 和峰值 UB 用量。若动态采集不可用，保留实际编译产物和板上计时即可。
- 记录 TileLang commit、设备号、执行命令。候选编译失败时附首个完整错误和失败前可用的 IR。
