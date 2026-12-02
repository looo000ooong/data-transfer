# p54 隔离测试融合核的 score epilogue

p53 的长 decode 分片原型通过全部精度，但 P6 两路分片设备时间为 16.18 µs，平面为 11.39 µs，P8 也相近。按精确单次 trace，在当前两级 selector 基础上，即使完全消除索引重映射，P6 的局部选择 7.026 加归并 3.346 µs，相对平面仅剩 1.013 µs 设备余量。P8 余量 1.412 µs。保留平面 selector 和 `p50_hist_register`，本轮改测 P2/P3 的 AIV score epilogue。

## 候选

| 变体 | 改动 |
|---|---|
| `p50_hist_register` | 已通过全部 8 例精度的对照 |
| `p54_epilogue_unroll4` | 32 个头按 8 组循环，每组展开 4 个头。保留相加次序，检查能否减少循环开销并控制代码体积。p38 的整段展开 32 头已经回退 |
| `p54_epilogue_two_chains` | 两个 16 头向量累加链交错计算，最后合并，检查依赖链缩短能否抵消寄存器增加。浮点相加顺序改变，须通过原精度阈值与边界 |

两个候选均只改动当前 P2/P3 UB 融合核的 epilogue。保留 GEMM、C/V 同步、lengths、selector 以及 P1/P4–P8 的各自入口。它们改变 AIV score 工作的指令安排，跨组 C/V 交叠仍由同一个 PipeTimeline 实测。

```bash
cd dsv41-indexer/todo/p54
OUT=$(mktemp -d /tmp/indexer-p54.XXXXXX)
python build.py "$OUT/sources"
for name in p54_epilogue_unroll4 p54_epilogue_two_chains; do
    for i in 1 2 3 4 5 6 7 8; do
        python ../p40/validate.py "$OUT/sources" "P$i" p50_hist_register "$name" \
            >"$OUT/P$i-$name.log" 2>&1
    done
    for case in P2 P3; do
        python ../p49/edge.py "$OUT/sources/$name.py" "$case" >"$OUT/$case-$name-edge.log" 2>&1
    done
done
```

- P2/P3 要回传完整延迟、混合核设备时间和精度。对双链特别核对需要排序筛选的边界、并列以及接近阈值的分数。若失败，保留首个错误行、分数和索引，按原容差比较并停止为该候选评估收益。
- P3 用 [p51 的诊断构建说明](../p51/README.md) 先对 `p50_hist_register` 采 Source,PCSampling，另用干净版本采 PipeTimeline。确认同核 C/V 重叠及 epilogue 的等待窗口。比较候选同段活跃时间和可观测的寄存器/指令问题，标明数据截断。诊断构建的耗时只用于归因。
- P1 检查 256 列专用核，P4/P5 记录设备争用下的复测，P6–P8 保存长 decode 对照。P1–P8 均提交独立精度、同轮 CANN、p50/p90、原始样本及设备号。

回传 `ROUND_p54.md`、`RESULT.md`、候选 SHA256、TileLang/CANN 版本、ASC、同轮样本和 trace 或路径。WSL 复现使用 `../p49/lower.py SOURCE CASE OUT.asc`。

## WSL 离线证据

经 `wyl` 的 `/workspace/use_tilelang_main.sh` 使用 TileLang `b1950fcb`。两条候选均生成完整 P3 ASC，双链另生成 P2 ASC，容器产物为 `/tmp/indexer-p54/`。四头版本两路 AIV 都有 8 次外循环及带 `#pragma unroll` 的 4 次内循环。双链版有两组 8 元向量累加寄存器、16 次 head 循环与一次输出前合并。最终指令、寄存器分配及精度与延迟由工作机验证。
