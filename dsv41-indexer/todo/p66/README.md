# p66 对照融合 score 的 GEMM 与 Fixpipe 发射次序

p65 同设备的 P3 逐核采集显示，p64 相对 p60 的最慢 AIC/AIV 都缩短约 2.45 µs，普通调用继续约 0.910×。保留 p64 的 P3 任务顺序。CANN 的跨设备 profile 只作阶段线索：p64 的 Fixpipe/AIV Vec 中位数为 237/289 µs，CANN 约 120/219 µs。不同设备的采集、分派和阶段重叠使这些数值不能直接相减为剩余瓶颈。

## 两条候选

当前 P2/P3 的每个可见 K tile 在两组 query 上都执行 GEMM，分别写入已有的两个 L0C 槽，再经各自的 UB 缓冲到 AIV。两组计算结果、UB score 和原 top-k 保持相同。p37 曾经在分段 score 上测过两组 GEMM 提前发射，组件有收益，端到端未兑现。本轮在 p64 的 UB 融合调度上重新隔离这个顺序。

| 变体 | 变化 |
|---|---|
| `p66_gemm_pair_early` | 在源程序中先发两条 GEMM，再维持每组 Fixpipe 与对应 epilogue 的交接 |
| `p66_fixpipe_pair_early` | 同样先发两条 GEMM，随后先发两条独立的 L0C→UB 搬运，再做两段 epilogue |

两条候选沿用两个 L0C、两个 UB logits 缓冲和原 512 列 tile。收益假设是减少 Cube 等待或改善现有端口重叠。Fixpipe 搬运的字节数保持一致。候选实际指令先后仍由 lowering 及硬件同步决定，需检查 ASC 和设备流水。

```bash
cd dsv41-indexer/todo/p66
OUT=$(mktemp -d /tmp/indexer-p66.XXXXXX)
python build.py "$OUT/sources"
for variant in p66_gemm_pair_early p66_fixpipe_pair_early; do
    for i in 3 2 1 4 5 6 7 8; do
        python ../p40/validate.py "$OUT/sources" "P$i" p64_pair_wave_reverse "$variant" \
            >"$OUT/P$i-$variant.log" 2>&1
    done
    for case in P2 P3; do
        python ../p49/edge.py "$OUT/sources/$variant.py" "$case" >"$OUT/$case-$variant-edge.log" 2>&1
    done
done
```

- 两版若生成同一个调度，只计一次性能结论。若生成不同，分别比较 P2/P3 端到端和单段设备时间。首先核对第二条 GEMM 是否在第一个 Fixpipe 之前可发射、每批 UB 槽的数据与返回事件是否对应，以及下一 K tile 前是否有新增等待。用同一设备和输入做交错配对，分开采集 PipeTimeline 与常规 p50/p90。
- P2/P3 须通过独立精度、原地修改可见长度、相邻行和批边界；异常保存首错、ASC 与设备日志。P1、P4–P8 公共分派及精度照常回归。
- 回传 `ROUND_p66.md`、`RESULT.md`、八例原始样本、CANN 分母、生成源码 SHA256、设备/工具链身份、候选 ASC 和 P3 同设备 trace 路径。若无法采到逐阶段时间线，保留设备主核对照及覆盖缺口。

WSL 的 `wyl` 通过 `/workspace/use_tilelang_main.sh` 使用 TileLang `b1950fcb`，三份 P3 ASC 位于容器 `/tmp/indexer-p66/`。p64 与 Fixpipe 提前版实际仍是先两条 GEMM，再两条 Fixpipe，区别只在同组跨核 flag 的枚举顺序。GEMM 提前版的生成代码反而将第一条 Fixpipe 插在两条 GEMM 之间，属于有效的交替对照。优先上板验证后者，并以工作机同次 ASC 重新确认两条路径。设备时延、精度及真实任务重叠待测。
