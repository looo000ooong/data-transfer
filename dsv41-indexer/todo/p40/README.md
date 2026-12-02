# p40 显式 offset 与 CV 流水

以 p39 已修复 AIV 对同步的 `B_fix` 为实测对照。`C_fix` 用于复现无 offset 的 lowering。`C_offset` 从 `C_fix` 只改外层 `T.Pipelined`，加入 `annotations={"enable_offset": True}`。三者保留 GM scratch 和跨 AIV 的写后读同步。

WSL 的 TileLang `dceeb35e` 在 64 行、4 block 的真实融合源码中把 score 排到 stage 1、top-k 排到 stage 2。开关两侧都卡在 `InsertSync` 的跨 AIV 依赖覆盖。工作机使用实验记录对应的 TileLang 构建，先核对能否生成设备源码。单独的 GM 往返探针已经在 WSL 生成跨迭代索引，无需先改掉 GM 路径。

## 生成源码与采集 lowering

从仓根执行。

```bash
source /home/w00933195/env.sh
export ASCEND_RT_VISIBLE_DEVICES=3
cd dsv41-indexer/todo/p40
OUT=/tmp/indexer-p40
python run.py --out "$OUT" --prepare-only
for v in B_fix C_fix C_offset; do
    timeout 180 python lower.py "$OUT/sources/$v.py" --out "$OUT/lower-$v" >"$OUT/lower-$v.log" 2>&1
done
python run.py --out "$OUT" --reuse-source
```

默认逐例跑 P1–P8。P2/P3 同轮交替测 `B_fix` 与 `C_offset`，其余六例验公共回退路径。参考由 CPU Torch 独立计算，校验索引升序、有效范围、值和第 K 名边界。P2/P3 的 offset 候选额外用 NaN 污染 scratch 后重跑三次。CANN 复用同一批输入，打印 amortized 耗时。每例独立进程，失败后继续。

## 判读与回传

- 确认 `AutoSchedule` 中外层的 `kt`、`rnd` 是否分到不同 stage。检查 `LowerScheduledTIR` 是否生成错开的组索引和首尾谓词，记录实际片上缓冲版本数。
- 若 `InsertSync` 拒绝，回传完整错误、失败前的调度 IR 和实际 TileLang commit。定位 GM 读写区间、逻辑距离、两个 AIV 的 flag id 与 stage。跨 AIV 屏障有正确性作用，排查时保留它。
- 若能生成设备代码，优先跑 P2/P3，保留 `summary.json`、原始样本、生成代码和 P1–P8 结果。可用 `--cases P2 P3` 单独复测。仿真可用时，再量 `topk(g)` 与 `gemm(g+1)` 的实际重叠区间。
