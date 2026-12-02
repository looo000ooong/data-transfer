# p39 融合 score 与 top-k 的跨组流水

从仓根启动，默认对 B 和 C 各跑 P1–P8。每个 case 使用独立进程，校验后计时，单例失败后继续。输出包含完整候选、原始日志和 summary。

```bash
source /home/w00933195/env.sh
export ASCEND_RT_VISIBLE_DEVICES=3
cd dsv41-indexer/todo/p39
python run.py --out /tmp/indexer-p39
```

| 对照 | 实际执行 | 比较目的 |
|---|---|---|
| A | p38 mixed，两次 launch | 每例同轮基准。复用 p38 的 e2e 脚本，日志中的 p37 标签在本轮指 sources/A.py，即 mixed |
| B | 每核依次处理两组，每组四条 query，融合 GEMM、epilogue、整行 top-k | 衡量融合、分工和 K 复用合计的影响 |
| C | 与 B 相同，把外层两组改成 T.Pipelined(2, num_stages=2)，组私有缓冲放在循环内 | 检验编译器能否生成多缓冲并交叠相邻组的 C/V |

P2/P3 进入融合路径，每组拥有自己的全部有效 K tile，score 经 GM scratch 交给同核的 AIV，两个 AIV 各取一行做 top-k。每个 batch 使用自己的 K；按四行 lengths 最大值做 causal 剪枝。为使两个 AIV 收到各自行长度，当前 wrapper 将 lengths 展开到每行 64 个 int32，B/C 的端到端计时都包含这一步。其他六例走 mixed，并逐例检查回归。当前候选继承 mixed 的正权重测试范围。C 是自动流水实验，实际槽位数、跨核事件与 stall 位置应查生成代码。

## Linux agent 回传

1. 保留 summary 及每例的正确性、同轮 A/CANN、候选 P50/P90 和样本。修改在 sources/B.py 或 C.py 进行，用 `python run.py --out /tmp/indexer-p39 --reuse-source --only C` 复测。若 lowering 失败，保存第一个完整报错及对应 IR，尤其关注嵌套 Pipelined、L0C/UB 分配和 M-split dual_copy。
2. 用工作机已有的仿真采集器分别包住下列单 kernel 命令。先选 P2，P3 可通过 `--case P3` 指定。原始仿真输入和核号、group 映射、实际 kernel 名随 trace 一并记录。

   ```bash
   python trace_one.py /tmp/indexer-p39/sources/B.py --case P2
   python trace_one.py /tmp/indexer-p39/sources/C.py --case P2
   ```

3. 同一个 AIC 与配对 AIV 上，定位组 g 的直方图/compaction 与组 g+1 的第一条 GEMM，给出各自的起止时间和重叠区间。区分 score epilogue 的 V 指令与真正 top-k；核对 ready/free 事件、PIPE_ALL 及 scratch 写完到读出的依赖。记录 C 是否因槽位耗尽、全流水等待或 UB 溢出而失效。基线 CANN 同 shape 可追 arch35 ProcessBaseBlock、ProcessVec1 发回槽位及 isLastS2InnerLoop 上 ProcessTopK 的位置。源码里的调度机会须由时间线确认。
