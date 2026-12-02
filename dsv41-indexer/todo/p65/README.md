# p65 采集 P3 最慢块和流水差异

p64 将 P3 三轮均值从 439.77 降到 434.29 µs（−1.25%），同批为 CANN 的 0.909–0.912×。八例与 P3 边界均通过，p64 成为新对照。单次 trace 的混合核 433.82 → 430.66 µs，CANN 为 360.98 µs，设备本体仍相差约 70 µs。p64 没回传 per-core Occupancy/PipeTimeline，现有证据只能确认整核加速，无法确定来自最慢块、K 复用还是流水等待。本轮优先补齐这项测量。

## 同轮普通调用与诊断采集

```bash
cd dsv41-indexer/todo/p65
OUT=$(mktemp -d /tmp/indexer-p65.XXXXXX)
SOURCES=$(realpath ../../runs/p64-develop/sources)
for i in 3 2 1 4 5 6 7 8; do
    python ../p40/validate.py "$SOURCES" "P$i" p60_long_decode_fast p64_pair_wave_reverse \
        >"$OUT/P$i.log" 2>&1
done
bash collect_p3.sh "$OUT/diag"
```

采集脚本沿用 Harness 的 `msprof op` 工作流，在同设备、同输入规格上依次测 p60、p64 和 CANN。默认核名为近期普通调用 trace 已见到的 `main_kernel`、`LightningIndexerV2`，默认零次跳过。实际开始前核实当地 `msprof op --help` 的支持和真实命中。若核名或序号不一致，用 `TILELANG_KERNEL_NAME`、`CANN_KERNEL_NAME`、`TILELANG_SKIP`、`CANN_SKIP` 设置，再核对 `OpBasicInfo.csv`。需要时将 `PipeTimeline` 和 `Occupancy,Memory` 分两次运行。保留失败日志、可用采集范围与其余已成功结果。

- 用 `python summarize_pipe.py PATH_TO_P60/PipeUtilization.csv PATH_TO_P64/PipeUtilization.csv PATH_TO_CANN/PipeUtilization.csv` 输出每种核的覆盖、最慢三块、总时间与 pipe 用时的最小/中位/最大。WSL 已用 p46 归档 CSV 验证，解析到 28 条 AIC 和 56 条 AIV。历史 CSV 仅用于验证解析。
- 同一构建内，尽量将实际 block id、sub-block id 对应到 p64 的逻辑 pair 和末波，确认可观测的覆盖后比较最慢块。CANN 的核 ID 和 TileLang 不能按编号一对一比较，先确认实际分派。PipeUtilization 的各 pipe 可重叠，单独报告，时间线只在同一重放窗口内计算重叠或等待。
- 若 p64 最慢块显著缩短且主核变快，继续设计按组调度。若尾部变化不大而 K 传输或 L2 差异明显，先查任务顺序与搬运。若差距集中于 AIV，按可见区间把 Vector/Fixpipe 的事件映射到 score epilogue 或 selector，再选下一项改动。
- 回归覆盖全部八例。保留 P3 的两轮以上普通配对时延、p50/p90 原始样本和 CANN 版本。P1、P6 的异常分母须记录所在设备和同轮复测，避免与历史样本混用。

回传 `ROUND_p65.md`、`RESULT.md`、P3 三种实现的 `OpBasicInfo`、`PipeUtilization`、原始 Occupancy/PipeTimeline 与 Memory 产物或路径、核覆盖说明、八例日志、源码 SHA256 和 TileLang/CANN/设备信息。此轮使用现有 p60/p64 构建，无新算子源码。WSL 验证为 Bash 语法和归档解析，真实采集待工作机完成。
