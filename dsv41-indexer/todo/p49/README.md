# p49 把 P1 的实时 lengths 搬运移植到长 prefill

p48 在 TileLang `f31c019d`、950PR 的 P1 上验证了每 AIV 从 GM 直接读取一个 int32。现有 P1 融合入口 p50 为 14.82 µs，同轮打包对照 20.74 µs，CANN 23.57 µs。设备 busy 与 span 均为 13.54 µs，调用 trace 只剩融合核的 AIC/AIV 记录。该 trace 的粒度可确认辅助任务消失，是否在核内实现跨组 C/V 重叠仍需分 pipe 的时间线。其余各例沿用 p48 的 hybrid 路径。

## 本轮对照和候选

| 变体 | 改动 | 要验证的结果 |
|---|---|---|
| `p48_control` | 冻结 p48 的 P1 live + P2/P3 UB 融合 + decode | 同轮正确性、CANN 分母、设备时间 |
| `p49_live_lengths` | P2/P3 保留组级可见长度判定，将选择器的 64-int 打包搬运改为每 AIV 读取一个 int32 | 是否消失一次 BroadcastTo，混合核是否减少长度流量，端到端是否兑现 |
| `p49_mask_guard` | 在 live 基础上，UB 边界标记只用于 `cl > K` 且长度未对齐 64 lanes 的行 | 向量指令减少是否抵消新增分支，验证边界精度 |

当 `cl <= K` 时，恒等输出本身会屏蔽尾槽。当 `cl % 64 == 0` 时，选择器扫描的向量全部完整。guard 继续对其余需要选择的非对齐行写入 `-inf`，仍沿用原直方图、refinement、compaction 和 tie 处理。当前融合 kernel 只由 P2/P3 的已有 shape 分派触发。P1 延续已通过的专用入口，P4–P8 延续各自 decode 路径。

按标准用例的 lengths 静态计数，尾向量标记预计从 P2 的 4095 行减少到 3024 行，P3 从 8188 行减少到 6048 行。这个计数只覆盖单个边界标记 VF。

沿用 Harness analysis → develop 的分阶段归因。P3 p46 的 AIV Vec 65.6% 提示优先检查向量阶段，仍需按同一构建区分 epilogue 和 selector。现有 P2/P3 已在融合核内部消费 UB score，p49 不改变跨组同步。标杆的 C/V 服务靠显式管理分槽和标志位交接，移植整套流水前应先定位当前关键路径上的等待和活跃向量阶段。

## 上板顺序

```bash
cd dsv41-indexer/todo/p49
OUT=$(mktemp -d /tmp/indexer-p49.XXXXXX)
python build.py "$OUT/sources" --diagnostic
for i in 1 2 3 4 5 6 7 8; do
    python ../p40/validate.py "$OUT/sources" "P$i" \
        p48_control p49_live_lengths p49_mask_guard >"$OUT/P$i.log" 2>&1
done
for case in P2 P3; do
    for name in p48_control p49_live_lengths p49_mask_guard; do
        python edge.py "$OUT/sources/$name.py" "$case" >"$OUT/$case-$name-edge.log" 2>&1
    done
done
```

- P1 检查 256 列入口和同轮 p50。P2/P3 比较三个变体，核对相邻不同 lengths、原地更新和 511/512/513、575/576/577、2047/2048 的结果。记录有效分数、升序索引及无效槽。
- P4–P8 同样回报独立精度、p50/p90 和 CANN。P4/P5/P6 用交错样本及复跑区分上板噪声。若慢样本持续，先对 P5/P6 做完整调用 trace，核对 busy、span 和 kernel 间隙，再决定是否改 launch。
- P2/P3 在干净构建下对 live 与 control 采完整调用 trace，记录 BroadcastTo、混合核、间隙和完整 span。静态长度访问量按每 AIV 读取 4B 对比 256B，禁止将该比值当成总 GM 带宽或整核加速比。

## P3 指令采集

优先使用 Harness 的 `ascend950-device-profiling`，从干净 trace 确定 kernel 名、匹配序号，先保存 `msprof op --help`。现有自动分核方式用 `-g` 的诊断变体采集。先跑单条命令确认支持，再采另一种模式。以下 `KERNEL` 取实测名称，`SKIP` 取当前单次调用中匹配位置，确保命中目标混合核。

```bash
export INDEXER_DIAG_ASC="$OUT/p49_instr-P3.asc"
msprof op --aic-metrics=InstrTimeline \
    --kernel-name="$KERNEL" --launch-count=1 --launch-skip-before-match="$SKIP" \
    --replay-mode=kernel --output="$OUT/P3-instr" \
    python ../p43/profile_case.py "$OUT/sources/p49_instr.py" --case P3 --warmup 0 \
    >"$OUT/P3-instr.log" 2>&1
```

若逐指令受每 pipe 1024 条限制，单独换 `--aic-metrics=Source,PCSampling`、另存输出目录。使用 Harness 的 `parse_instr_timeline.py` 对齐 trace 和 `.asc`，记录每个采样物理核与 pipe、截断/丢失、WAIT 对应源码、score epilogue 和 selector 的可见窗口。采集不支持时回传命令、工具版本与首个错误。诊断时间与正式性能数据独立记录。

回传 `ROUND_p49.md`、`RESULT.md`、原始样本/trace 或产物路径、生成源码 SHA256，以及 TileLang/CANN/标杆版本。

## WSL 离线证据

`wyl` 容器通过 `/workspace/use_tilelang_main.sh` 使用 TileLang `b1950fcb`。完整 P2/P3 使用 `lower.py SOURCE CASE OUT.asc`，ASC 与日志位于容器 `/tmp/indexer-p49/`。live 相对 control 将两路 selector 的 `asc_copy_gm2ub_align` 从 256B 降到 4B，GM 源分别指向本组偶数行和相邻奇数行。guard 在两路 AIV 生成的分支中包含 `cl > 512` 和 `cl & 63`，这两项都在调用尾向量标记 VF 前检查。

这些结果来自生成代码。目标工作机上的 4B P2/P3 正确性、Bisheng 诊断编译和性能等待执行。
