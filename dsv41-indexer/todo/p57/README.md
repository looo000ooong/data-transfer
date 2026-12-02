# p57 区分 P4/P5 的封装、分配与提交开销

p56 的 P4 128 列版本通过全部精度，2048 列 dense score 的最大绝对误差为 3.05e−5。活跃 Cube 从 8 增至 16 后，P4 score 设备时间由 2.73 增至 2.96 µs，端到端为 21.39 → 21.42 µs。保留 256 列和 `p50_hist_register`。当前证据不支持继续做复杂的 64 列、28 核布局。更多 Q/weights 读取与固定开销是可能解释，暂无单独计数拆开。

p56 回传含 P4 两份 trace；P5 的预分配诊断仍待执行。P5 对照本身从 p55 的 23.58 µs 到 p56 的 24.44 µs，CANN 从 18.82 到 25.94 µs，同轮比值因此从 0.798× 到 1.054×。后续以配对绝对时长和重复测量裁决。P4 单次 trace 的 busy 为 5.44 µs，span 77.59 µs；p55 的 P5 为 9.29/90.4 µs。带 profiler 的单次提交间隔用于定位，不能当作普通循环 p50 的差值。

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
    python decode_submit.py "$SRC" "$case" --trace-dir "$OUT/$case-trace" \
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

回传 `ROUND_p57.md`、`RESULT.md`、P1–P8 样本、P4/P5 三条路径的源码 SHA256、正确性、计时与 trace 路径、设备号及编译器/标杆版本。
