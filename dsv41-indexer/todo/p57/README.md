# p57 区分 P4/P5 的封装、分配与提交开销

p56 的 P4 128 列版本通过全部精度，2048 列 dense score 的最大绝对误差为 3.05e−5。活跃 Cube 从 8 增至 16 后，P4 score 设备时间由 2.73 增至 2.96 µs，端到端为 21.39 → 21.42 µs。保留 256 列和 `p50_hist_register`。当前证据不支持继续做复杂的 64 列、28 核布局。更多 Q/weights 读取与固定开销是可能解释，暂无单独计数拆开。

p56 已补回 P5 诊断。同一批输入，公开入口 23.31 µs，预分配且直接调用同样两段 kernel 为 10.12 µs，两条路径的设备工作量分别约 9.73、10.13 µs。差距主要落在设备计算之外，且旧实验同时去掉了多项封装开销。本轮用中间对照区分封装和分配。P5 的 CANN 分母从 p55 的 18.82 到 p56 的 25.94 µs，应配对重测。P4 单次 trace 的 busy 为 5.44 µs，span 77.59 µs。带 profiler 的单次提交间隔用于定位，不能当作普通循环 p50 的差值。

## 同样两次 kernel 提交的三种调用

| 方式 | 测量内容 |
|---|---|
| `wrapped` | 正常公开入口 |
| `bound` | 输入视图与 JIT 绑定提前完成，调用内仍分配新的 score、indices 和 values，与一般输出生命周期一致 |
| `reused` | 在 bound 基础上复用调用者自持缓冲，固定一个 stream 依次运行，用于量化分配成本 |

三条路径都使用 p50 的 256 列 score 和同一独立 top-k。WSL 容器 `wyl` 在 `/workspace/use_tilelang_main.sh` 下使用 TileLang `b1950fcb`，已核对同一 p50 源生成 P4/P5 的 256 列 MMAD，以及 top-k 分别只让 1/16 个 block 做计算。ASC 位于容器 `/tmp/indexer-p4-inspect/` 和 `/tmp/indexer-p55/`。新脚本的设备精度和时延等待工作机验证。

```bash
cd dsv41-indexer/todo/p57
OUT=$(mktemp -d /tmp/indexer-p57.XXXXXX)
SRC=$(realpath ../../runs/p56-develop/sources/p50_hist_register.py)
for case in P4 P5; do
    python decode_submit.py "$SRC" "$case" --compare-cann --trace-dir "$OUT/$case-trace" \
        >"$OUT/$case-submit.log" 2>&1
done
for i in 1 2 3 4 5 6 7 8; do
    python ../p40/validate.py "$(dirname "$SRC")" "P$i" p50_hist_register \
        >"$OUT/P$i-control.log" 2>&1
done
```

- 首先核对三条路径的 P4/P5 独立精度。用不带 profiler 的交错重复样本比较 p50/p90，再用三个单次 trace 检查设备仍为 score+top-k、两段时长及提交间隔。确认情况稳定时，在同一设备复跑控制组和 CANN。
- 若 `bound` 相对 `wrapped` 明显收益，下一轮试缓存与输入地址无关的 shape 专用派发。若只有 `reused` 兑现，先评估调用方可否显式持有工作区及输出的所有权。若三路接近，再依据带 profiler 的任务位置检查两次提交空档或设备本体。
- P1–P8 仍同轮回传精度、普通调用 p50/p90 和 CANN，P7/P8 的 0.9× 边界用重复样本报告。

## 为什么每核一个 tile 仍可能慢于 CANN

P4 的 score 有 8 个逻辑 tile，每活跃 Cube 各一个；P5 的 16 个 batch 各有 8 个 tile，共 128 个。P6–P8 也各有 128 个 tile，均由 28 个 block 的 persistent 分派运行多轮。P4 单 tile 仍包含 Q/K 搬运、GEMM、Fixpipe、双 AIV epilogue 和 logits 写回。独立 top-k 需要另一次提交并读回 logits，每核只执行一次 MMAD 只消除了 score 的同核下一 tile。

用上述命令在同一输入及同一设备采 CANN 和 TileLang 的原生 trace，且在计时前完成 CANN metadata。记录实际命中 kernel 名与各 stage/block 的工作粒度，设备任务数、busy/span、CPU enqueue/dequeue 和设备间隔都分开。TileLang 还需保留 score 写 logits 与 top-k 读 logits 的地址空间。CANN 对照先核实已加载的实现和分派，再比较跨核 flag、GM/UB 中间结果交接、局部选择与归并；若 baseline 单独阶段无法从 trace 拆出，如实报告合并的设备任务时间。若差距主要出现于普通入口而 `bound/reused` 的设备任务和耗时相近，优先处理调用开销。若 TileLang 的设备 busy 本身更高，再采同一拷贝和同步窗口定位设备本体。

回传 `ROUND_p57.md`、`RESULT.md`、P1–P8 样本、P4/P5 三条路径的源码 SHA256、正确性、计时与 trace 路径、设备号及编译器/标杆版本。
