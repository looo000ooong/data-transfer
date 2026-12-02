# p52 只清零候选压紧后的尾向量

p51 两条 refinement VF 合并候选都通过八例精度，P2/P3 同轮回退 0.36–4.72%。生成代码确认改动已生效，现有证据还不足以归因到寄存器压力或某一条同步。p52 用 `p50_hist_register` 做对照，直接减少独立于 refinement 调度的 UB 写入。

当前 compaction 在 scatter 前先清零整个候选值缓冲，融合核每行最多执行 32 条向量清零，独立 top-k 每行 128 条。scatter 的 prefix index 将有效候选密集写到 `[0, count)`。后续 refinement、计数和输出最多只读取到向 64 对齐后的 `count`。候选 `p52_compact_tail` 只在有尾槽时以带掩码的 store 清零这一向量的末尾。原值、零填充值、计数和候选顺序均保持，尾清零后加流水屏障。预期是每个进入 selector 的行只执行零或一次向量清零，实际收益需减去新增分支和屏障。

## 上板

```bash
cd dsv41-indexer/todo/p52
OUT=$(mktemp -d /tmp/indexer-p52.XXXXXX)
python build.py "$OUT/sources"
for i in 1 2 3 4 5 6 7 8; do
    python ../p40/validate.py "$OUT/sources" "P$i" p50_hist_register p52_compact_tail \
        >"$OUT/P$i.log" 2>&1
done
for name in p50_hist_register p52_compact_tail; do
    python tail_check.py "$OUT/sources/$name.py" >"$OUT/$name-tail.log" 2>&1
    for case in P2 P3; do
        python ../p49/edge.py "$OUT/sources/$name.py" "$case" >"$OUT/$case-$name-edge.log" 2>&1
    done
done
```

- `tail_check.py` 构造高分并列及候选数量落在 64 的边界两侧的输入，检查分数、升序索引和边界精度。若两条路径都失败，保留控制组失败输入并避免把它当成本次新增回归。若只有新候选失败，保留首个失败行、输入和 ASC 并停止性能验收。
- P1 检查逻辑 256 列与专用核。P2/P3 核对同轮完整延迟和混合核设备时间。P4/P5 复测短 decode 的 p50/p90。P6–P8 重点比较独立 top-k 设备时间和整次调用，保留真实 kernel 名、busy、span 和 launch 间隔。p51 的 P6 top-k 10.81 µs，span 84.05 µs，属于 profiler 的采样口径。遇 507035 或负载异常时记录设备和首错，换可用设备重跑同一配对。
- P3 的 C/V 归因继续按 Harness 分开采 `Source,PCSampling` 和干净版 `Default,PipeTimeline`，已有 [p51 说明](../p51/README.md)。保留 trace 覆盖和截断信息，使用同一构建的 ASC 映射 Fixpipe、epilogue 与 top-k 的 wait。p52 的补零只改变 V 核内部工作量。跨组流水是否有收益继续由同核时间线和等待来判断。

回传 `ROUND_p52.md`、`RESULT.md`、P1–P8 原始样本、源 SHA256、设备与 TileLang/CANN 版本。P6–P8 至少保存一对长 decode 的干净 top-k trace 或可访问路径。保留失败或降速的变体数据。

## WSL 离线证据

经 `/workspace/use_tilelang_main.sh` 用 TileLang `b1950fcb` 生成完整 P2/P3 融合核及 P6 独立 top-k 的 ASC。容器 `/tmp/indexer-p52` 保留日志和代码。P3 两路 AIV 和 P6 均生成 `count & 63` 的尾条件，`vcmp_ge` 掩码控制一次 `vsts_norm`，地址向下对齐到候选数所在的 64 槽向量。上板精度与延迟仍需验证。
