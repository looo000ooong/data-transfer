# p50 保留已验证的 lengths 搬运，隔离测试选择器

p49 的 `p48_control` 通过 P1–P8 独立精度。P2/P3 的 4B lengths 变体分别在第 1063、563 行出现越界索引，联合尾屏蔽条件的 P2 也失败。上述变体没有合格的 P2/P3 性能。P1 同轮 p50 14.43 µs，CANN 20.11 µs，比例 1.39。p48 的 1.59 属于上一轮，分别保留。

## 为什么先保留打包

复查 WSL TileLang `b1950fcb` 生成的 P3 ASC，成功控制组的两路 AIV 分别从 `cl_pack[row]` 和 `cl_pack[row+1]` 取长度，并向 `out_idx[row]` 和 `out_idx[row+1]` 各写 512 个 int32。失败候选的写回地址完全相同，两个 4B 源分别是 `cl[row]` 和 `cl[row+1]`。这说明本机 lowering 里的行映射对应正确。工作机用 `f31c019d`，须比对该版本同一次编译的 ASC，才能定性行地址、短搬运或同步。普通 `T.copy(cl[row:row+1])` 复测把相同长度用于相邻行，P2 的第 0、1 行可见长度分别为 0、1，不能用这次失败证明两路本应取同值。

p50 两条候选都从实际通过的 p49 控制组生成并保留 256B 打包读取。p46 把已打包的长度降到 32B 时收益约 0.5%，本轮优先测 selector 变化。

| 变体 | 变化 | 用例 |
|---|---|---|
| `p48_control` | p49 同轮精度通过的源码 | P1–P8 |
| `p50_packed_guard` | 只在 `cl > K` 且尾向量有无效 lane 时标记 score。恒等输出自行填无效槽 | P2/P3 |
| `p50_hist_register` | `n <= 32768` 时在同一个 VF 计算和消费直方图缩放因子，用向量寄存器乘法替代循环内 UB 标量读。直方图从寄存器初始化，缩放值仍写回给 bin search。长行分块扫描分支保留原有逻辑 | P2–P8，P1 回归 |
| `p50_packed_instr` | 在成功控制组的融合核加 `-g`，保存当次 JIT 生成的 ASC | P3 诊断 |

## 上板验证

```bash
cd dsv41-indexer/todo/p50
OUT=$(mktemp -d /tmp/indexer-p50.XXXXXX)
python build.py "$OUT/sources"

for i in 1 2 3 4 5 6 7 8; do
    python ../p40/validate.py "$OUT/sources" "P$i" p48_control p50_hist_register \
        >"$OUT/P$i-hist.log" 2>&1
done
for case in P2 P3; do
    python ../p40/validate.py "$OUT/sources" "$case" p48_control p50_packed_guard \
        >"$OUT/$case-guard.log" 2>&1
    for name in p48_control p50_packed_guard p50_hist_register; do
        python ../p49/edge.py "$OUT/sources/$name.py" "$case" \
            >"$OUT/$case-$name-edge.log" 2>&1
    done
done
```

- P2/P3 的相邻行覆盖 0/1、63/64/65、511/512/513、575/576/577 和 2047/2048。记录同一个 lengths tensor 原地修改前后的值、升序索引与无效槽。若精度失败，单独运行 `validate.py … CASE p48_control` 保住同轮对照，保留首个失败行、它的可见长度和生成源码。未通过精度的变体不参与性能比较。
- P4/P5 记录实际短 decode 的设备 busy、完整 span 和 p50/p90。P6/P8 在 p49 的控制分别为 22.10/22.05 µs，CANN 为 20.17/18.90 µs，优先采长 decode 的独立 top-k 单段时长和完整调用账。P7 也照常跑，并注明 P6–P8 在现有 benchmark 中共享长度和 shape。若 P7 和 P8 的分母再次明显不同，同设备相同输入轮替采两次并核对实际 CANN kernel 名。P1 检查逻辑 256 列和专用融合入口。

## 指令和流水采集

P3 优先使用已通过精度的 packed 控制做 Harness `ascend950-device-profiling`。先用干净版本核对真实 kernel 名和序号。p46 的 65.6% AIV Vec 利用率只说明该 pipe 忙，需将本次 `InstrTimeline` 的可见窗口或 `Source,PCSampling` 映射到本次 ASC。以下按 `msprof op --help` 确认实装参数，`KERNEL`、`SKIP` 使用已核实值。

```bash
msprof op --help >"$OUT/msprof-op-help.txt" 2>&1
export INDEXER_DIAG_ASC="$OUT/p50_packed_instr-P3.asc"
msprof op --aic-metrics=InstrTimeline \
    --kernel-name="$KERNEL" --launch-count=1 --launch-skip-before-match="$SKIP" \
    --replay-mode=kernel --output="$OUT/P3-instr" \
    python ../p43/profile_case.py "$OUT/sources/p50_packed_instr.py" --case P3 --warmup 0 \
    >"$OUT/P3-instr.log" 2>&1
```

逐指令达到 1024 条每 pipe 上限时，保留截断信息，另采 `--aic-metrics=Source,PCSampling`。要验证跨组 C/V 重叠，另跑干净构建的 `Default,PipeTimeline`，对齐同核、同轮待处理组的 score 和选择阶段，报告向量忙时与 C 核运行区间、等待及覆盖。诊断时间和正式延迟使用各自构建。若设备再出现 507035，保留首错和设备号，优先在可用设备上完成控制组与干净候选，再重跑诊断。

回传 `ROUND_p50.md`、`RESULT.md`、原始 samples、候选 SHA256、TileLang/CANN/标杆身份、设备号、ASC 与实际 trace 路径。P2/P3 lowering 可用 `../p49/lower.py SOURCE CASE OUT.asc`，P4–P8 的独立 top-k 可用 `lower_decode.py SOURCE CASE OUT.asc`。

## WSL 离线验证

在 `wyl` 容器经 `/workspace/use_tilelang_main.sh` 使用 TileLang `b1950fcb`。guard 和 hist 均生成完整 P2/P3 ASC，独立 hist 生成 P5/P6 ASC，P6 也生成了控制组。产物及日志位于容器 `/tmp/indexer-p50`。guard 保留 `cl_pack` 的 256B 搬运，两路条件都检查 `cl > 512` 及 `cl & 63`。P6 hist 的 `vdiv` 与 `chistv2` 位于同一个 VF，扫描使用 `simd_inst::vmul(x, inv, …)`，控制组的 `vmuls(x, UB[scale], …)` 不再出现在第一遍直方图的循环里。该证据覆盖生成代码，Bisheng 编译、950PR 精度及延迟由工作机验证。
