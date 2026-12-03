# p67 分开验证 P3 两侧 MTE2 的预取

p66 的 P2/P3 精度通过，但交换同一 tile 里的 GEMM/Fixpipe 发射顺序未改进时延，p64 仍为对照。用户仿真显示 AIC 的 MTE2 与 GEMM/Fixpipe 交错串行，AIV 的 MTE2 与 VF 也交错串行。本轮按搬运对象分别验证，优先排查跨 tile 的发射和缓冲依赖。

## AIC

p64 的 ASC 中，组头把两份 Q 由 GM 搬到 L1。每次 K 循环先把当前 512×128 的 bf16 K tile 从 GM 搬到 L1（128 KiB），等 MTE2→MTE1 后执行两次 GEMM，再把两份 L0C 的分数搬到 AIV。虽然原来已生成两个 K L1 槽，K 搬运与消费仍在同一逻辑迭代内发射。

`p67_k_offset` 将 K 搬运和 GEMM/Fixpipe 放进同一 `T.Pipelined` 下的 Stage 0/1，启用 offset，显式保留两份 K L1。目标是让 K(k+1) 的 MTE2 与 K(k) 的 Fixpipe/GEMM 区间重叠。两阶段各自判断该逻辑 tile 可见。首个预取是填充，最后一轮只排空当前消费。不能以槽数或源程序顺序代替真实重叠。

## AIV

p64 的 AIV MTE2 搬的是两份 weights 和每个 selector round 的对齐 lengths。score 本体由 Fixpipe 写入 UB，后续 top-k 直接读 UB。原路径在 selector 的 round 循环里搬一条 lengths，随后等 MTE2→Scalar 才读取并选择。

`p67_lengths_prefetch` 把同一组的两条 lengths 分别搬到两个独立的 256B 槽，生成代码把两次搬运移到 score epilogue 循环前，lengths 的消费与原行映射保留在选择阶段。验证这两次搬运能否落入前序 epilogue/等待期间，以及 round 间的 MTE2 是否消失。组头 weights 仍维持原调度，若原 trace 的主要 MTE2 空泡对应 weights，需要下一步隔离组间的 weight 槽和消费依赖。本版的两轮 selector 在源码展开，另关注代码体积与指令开销。

## 实测

```bash
cd dsv41-indexer/todo/p67
OUT=$(mktemp -d /tmp/indexer-p67.XXXXXX)
python build.py "$OUT/sources"
for name in p67_k_offset p67_lengths_prefetch; do
    for case in P3 P2; do
        python ../p49/edge.py "$OUT/sources/$name.py" "$case" >"$OUT/$case-$name-edge.log" 2>&1
    done
    for i in 3 2 1 4 5 6 7 8; do
        python ../p40/validate.py "$OUT/sources" "P$i" p64_pair_wave_reverse "$name" \
            >"$OUT/P$i-$name.log" 2>&1
    done
done
```

- 同一 P3 输入、同一构建分别采完整 AIC/AIV pipe 事件、实际地址、完成时间和 WAIT。核对 AIC 两槽的生产/消费对应、跳过 tile 时的事件配对；量化 MTE2×FIXP、MTE2×CUBE 和 AIV MTE2×VECTOR 的交集与未隐藏时间。按稳态区间与启动/排空区间分别报告，同核同次 trace 内计算。
- AIC 的 MTE2 按 Q 与 K 拆，AIV 按 weights 与 lengths 拆。两版都先做 P2/P3 的 511/512/513 等长度边界、相邻不等和原地更新。特别保存首个精度失败、死等或同步错误。不要用单核截图外推全核。
- 保留普通 P3 时延、设备主核时间、同批 CANN 分母，以及全部八例正确性和延迟。回传 `ROUND_p67.md`、`RESULT.md`、带 source SHA256 的 ASC、TileLang/CANN/模拟器构建身份及完整 trace 或可访问路径。

## WSL 生成代码验证

`wyl` 使用 `/workspace/use_tilelang_main.sh` 下的 TileLang `b1950fcb`。两条 P3 ASC 位于 `/tmp/indexer-p67/`。

- AIC 的 offset 循环生成 5 个阶段步。第 `kt` 步向槽 `kt & 1` 搬 K，计算读取槽 `(kt+1) & 1`，即上一逻辑 tile。两槽物理间距为 65536 个 bf16，等于一个完整 tile。曾尝试自动双缓冲及显式版本注解，offset lowering 仍只生成单槽。最终候选使用三维 L1 布局的独立槽。生成代码仍保留 `PIPE_MTE1→PIPE_MTE2` 返还事件，须确认它在实测中何时满足，以及 MTE2 是否确实与前一 tile 的 Fixpipe 重叠。
- AIV 两次 `cl_pack` 搬运使用独立 UB 目标并出现在两路 AIV 的 `kt` 循环前。ASM 及设备/仿真事件中仍需区分 weights、lengths 与同步等待。离线生成代码仅确认调度与地址，不证明重叠或提速。
