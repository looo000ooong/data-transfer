# p51 在 SIMD VF 内完成直方图 refinement

p50 的 `p50_hist_register` 在全部 8 例通过独立精度，P2 从 237.21 降到 230.67 µs，P3 从 456.73 降到 440.10 µs。相对同轮 CANN 分别为 0.944×、0.899×。尾向量 guard 的 P2 收益约 0.29%，保留为历史对照。P4 受设备争用影响，P6 两次 CANN 分母变化明显，两例暂不采用 p50 的相对性能结论。

## 候选和验收

| 变体 | 变化 |
|---|---|
| `p50_hist_register` | 冻结 p50 上板通过源码 |
| `p51_refine_fused` | 将每一层 refinement 的直方图和 bin search 放入同一个 VF，直接消费 `cum`，减一次 256B UB 写回和一次 UB 回读以及两段之间的 PIPE_ALL |
| `p51_refine_operands` | 在上条基础上，把当前层的 `lo` 和 `inv` 留在寄存器。扫描复用打满的 `inv` 向量，bin search 复用 `lo` 和 `inv`，避免循环反复读取 UB 缩放 |

保持三层 refinement、现有 FP32 运算次序、并列处理、输出写回和每层末尾同步。每层 commit 仍将下一层的状态写回 UB，p51 的融合发生在向量阶段内部。P1 继续使用恒等专用核，P4–P8 的 score 或 K 分片分派沿用 p50。

```bash
cd dsv41-indexer/todo/p51
OUT=$(mktemp -d /tmp/indexer-p51.XXXXXX)
python build.py "$OUT/sources"
for variant in p51_refine_fused p51_refine_operands; do
    for i in 1 2 3 4 5 6 7 8; do
        python ../p40/validate.py "$OUT/sources" "P$i" p50_hist_register "$variant" \
            >"$OUT/P$i-$variant.log" 2>&1
    done
    for case in P2 P3; do
        python ../p49/edge.py "$OUT/sources/$variant.py" "$case" \
            >"$OUT/$case-$variant-edge.log" 2>&1
    done
done
```

- P2/P3 先做 reference 与边界精度，再比较两个改变相对同轮基准的 p50、p90 和实际混合核时间。边界包括相邻长度不同和同一 lengths tensor 原地修改。若候选失败，保留首错并继续另一候选。
- P1 检查逻辑 256 列与 p50/p90。P4/P5 交错重测短 decode。P6/P7/P8 重测长 decode，同设备、同输入确认 CANN 调度。P6/P8 的 p50 上轮采样显示 top-k 单段约 10.6–10.7 µs，重点比较干净构建的这个设备区间。另采整次调用的 busy/span 和 launch 间隔。p50 的 profiler span 与普通循环摊销统计的采集口径不同，分别报告。

## C/V 归因

p50 的 P3 InstrTimeline 采到了 `main_kernel`，但多个 pipe 有 1024 条上限/data loss。VF 22.6% 和 WAIT_FLAG 10.3% 只描述采样窗口，不能给整个 kernel 下结论。先保留 p50 原始 `OPPROF*` 和日志，再按 Harness 分开采 `Source,PCSampling` 与干净版 `Default,PipeTimeline`。把 wait 所对应的 score Fixpipe、AIV epilogue、refinement/输出分别映射到源码，同一 core 上只比较同一重放的区间。若后续再试跨组 C/V 流水，用这些区间判断是否存在可覆盖的 Vector 工作和 Cube 空档。

需要带源码行的构建时，执行 `python build.py "$OUT/diag" --diagnostic p51_refine_operands`，可将参数换成实际对照或胜出的候选。设置 `INDEXER_DIAG_ASC="$OUT/p51-P3.asc"`，沿用 [p50 命令](../p50/README.md) 中核名/序号验证及 `profile_case.py`，诊断源改为 `"$OUT/diag/p51_instr.py"`。精度、性能及诊断保留各自构建身份。

回传 `ROUND_p51.md`、`RESULT.md`、每个 case 的原始 samples、CANN/TileLang/设备身份、源文件 SHA256、完整 ASC 和原始 trace 或路径。P3 若本轮仍无阶段映射，注明是采集覆盖、解析还是设备问题。

## WSL 离线证据

用 `wyl` 的 `/workspace/use_tilelang_main.sh` 和 TileLang `b1950fcb`，两条候选均完成 P3 融合核及 P6 独立 top-k lowering，operands 也完成 P2 lowering。生成代码里 refinement 的 `chistv2` 和对 `cum` 的 `vcmps_le` 同处一个 VF，operands 的 P3 两路 AIV 和 P6 都在扫描循环里直接使用 `iv` 向量。ASC/日志位于容器 `/tmp/indexer-p51`。这一步确认生成代码，上板精度和收益待测。
