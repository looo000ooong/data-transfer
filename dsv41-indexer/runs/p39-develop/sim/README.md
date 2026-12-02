# p39 手动仿真包（B/C 融合 score+topk）

服务器：162 (`141.61.15.162`)，目录：`/home/w00933195/p39-sim/`

## 文件

| 文件 | 说明 |
|---|---|
| `sources/B.py` | todo/p39 生成的原始 B（`T.serial(2)` 外层） |
| `sources/C.py` | todo/p39 生成的原始 C（`T.Pipelined(2, num_stages=2)` 外层） |
| `sources/B_fix.py` | B + AIV 对同步（**推荐跑这个**） |
| `sources/C_fix.py` | C + AIV 对同步（**推荐跑这个**） |
| `trace_one.py` | 单次 kernel 调用，P2/P3 输入（来自 `todo/p39`） |
| `trace_small.py` | 缩小版：64 行 / 4 block / cl=2048，几分钟出结果 |
| `parse_trace.py` | 解析 `OPPROF_*/simulator/*/trace.json`，输出每个 core 的 pipe 忙时与 MTE2/MTE3 时间线 |
| `run_sim.sh` | 一键跑 B_fix/C_fix |

## 先跑缩小版（建议）

```bash
cd /home/w00933195/p39-sim
SMALL=1 DEV=4 ./run_sim.sh
```

约几分钟，产物在 `/tmp/p39_sim_manual/B_fix_small/OPPROF_*/`。

## 全量 P2（很慢，单核 30 分钟以上）

```bash
cd /home/w00933195/p39-sim
CASE=P2 LAUNCH=2 DEV=4 ./run_sim.sh
```

`LAUNCH=2` 是为了同时抓到 AIC 和 AIV 两次 launch；如果日志里只出现
`..._mix_aiv`，先确认 `OPPROF_*/dump/core0.cubecore0.instr_popped_log.dump`
是否非 0。为 0 说明 AIC 没被采集，需要：

```bash
msprof op simulator --soc-version=Ascend950PR_9589 \
  --kernel-name="*mix_aic*" --launch-count=1 \
  --aic-metrics=PipeUtilization,ResourceConflictRatio \
  --output=/tmp/p39_sim_manual/B_aic \
  /home/w00933195/tileops-venv/bin/python trace_one.py sources/B_fix.py --case P2
```

（`--kernel-name` 是通配过滤，受 `--launch-count` 约束。）

## 解析

```bash
python parse_trace.py /tmp/p39_sim_manual/B_fix/OPPROF_xxx            # 每核汇总
python parse_trace.py /tmp/p39_sim_manual/B_fix/OPPROF_xxx \
    --core core0.veccore0 --csv /tmp/core0.csv                        # 时间线 CSV
```

## 需要回答的问题与判读方法

1. **组 g 的 topk 与组 g+1 的第一条 GEMM 的起止/重叠**
   - AIV 侧：topk 的起点是那条**大 MTE2**（把整行 `o` 从 GM 读回 UB，P2 为 8 KiB），
     终点是 `out_idx/out_val` 的 MTE3 写回。组 g+1 的 epilogue 是随后的一串
     `VF_SIMT` + 1 KiB MTE3（写 `o`）。
   - AIC 侧：`CUBE`/`FIX` pipe 上的事件就是 GEMM 与 fixpipe。
   - 重叠 = AIC 的 GEMM 区间 ∩ AIV 的 topk 区间。
2. **区分 score epilogue 的 V 指令与真正的 top-k**
   - epilogue：`VF_SIMT` 与 1 KiB `MTE3` 写 `o` 交替；
   - topk：大 `MTE2` 读 `o` 之后的所有 `VF_SIMT`。
3. **ready/free、PIPE_ALL、scratch 写→读依赖**
   - 在 trace 里 grep `asc_sync_subblock_arrive` / `asc_sync_subblock_wait`
     （修复后新增，位于 epilogue 写 `o` 之后、topk 读 `o` 之前）；
   - `asc_sync()` = 本核 `pipe_barrier(PIPE_ALL)`，**不是跨核屏障**；
   - 原始 B/C 没有 subblock 标志，这正是竞态来源。
4. **C 是否因槽位耗尽/全流水等待/UB 溢出失效**
   - 已确认 C 与 B 的 `device_kernel.asc` **逐字节相同**（`T.Pipelined(2)` 是 no-op），
     所以 C 不会因流水失效，也不会有额外重叠；仿真只需验证这一点。

## 已确认的 bug 与修复

原始 B/C 的 AIV 写 `o` 是**按列分给两个 AIV**（每个 AIV 写每 512 列中的 256 列），
但 topk 读 `o` 是**按整行**（AIV0 读偶数行、AIV1 读奇数行），因此 AIV0 会读到
AIV1 尚未写完的列。`T.ascend_pipe_barrier("PIPE_ALL")` 只同步本核，无法覆盖。

修复（`B_fix.py` / `C_fix.py`，在 kt 循环后的 barrier 之后、`for rnd` 之前）：

```python
T.ascend_cross_core_set_flag(1, "PIPE_MTE3", 0)   # mode 1 = subblock (AIV0<->AIV1)
T.ascend_cross_core_wait_flag(1, "PIPE_MTE2", 0)
```

验证：把 scratch 预先填 NaN 后连跑 6 次，原始 B 出现 0–9 个坏行，B_fix 6/6 次 0 坏行。
代价：P2 275.3→278.0 µs (+1.0%)，P3 544.0→550.4 µs (+1.2%)。
