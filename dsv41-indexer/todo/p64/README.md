# p64 对照 P3 persistent block 的任务分配

p63 的两条改动均通过精度，但 P3 端到端分别回退 3.67% 和 2.88%，设备主核同向变慢。保留 p60。该对照三轮 P3 为 0.899–0.901×，在 0.9× 上下浮动。p63 单次 trace 的 TileLang 主核约 434.4 µs、CANN 约 361.1 µs。独立指令的删减未兑现；本轮改测同样工作在 28 个 block 之间的分布和尾部。

## 候选

`p64_pair_wave_reverse` 只在 P3 的 `B=4、S=2048` 融合核启用。继续按 28 个 block 分波处理 1024 个 query pair，每个 pair 共 8 行。偶数波用原顺序，奇数波在本波的有效范围内反向编号，最后一波按真实宽度反向。每个 pair 仍按原 row/batch 计算与写回，动态 lengths 保持原值；AIC 与两路 AIV 使用同一逻辑 pair。P2 和其它公开入口的调度保持。

`estimate_p3.py` 在标准 lengths 上检查 1024 个 pair 各出现一次。静态估算 P3 每块实际 score K tile 数从 176–190 改到 180–188，每块负责的可见元素从 282384–317172 改到 292532–309392。只是分派工作量，不包含 cache 行为、同步和选分布的差异。新增任务映射的标量成本也要一并测量。

```bash
cd dsv41-indexer/todo/p64
OUT=$(mktemp -d /tmp/indexer-p64.XXXXXX)
python estimate_p3.py
python build.py "$OUT/sources"
for i in 3 2 1 4 5 6 7 8; do
    python ../p40/validate.py "$OUT/sources" "P$i" p60_long_decode_fast p64_pair_wave_reverse \
        >"$OUT/P$i.log" 2>&1
done
for name in p60_long_decode_fast p64_pair_wave_reverse; do
    python ../p49/edge.py "$OUT/sources/$name.py" P3 >"$OUT/P3-$name-edge.log" 2>&1
done
```

- P3 比较相邻长度不同、原地修改、batch 交界和最后一组。确认各 block 每组的 Q/K、lengths 和输出地址仍对应同一 pair。若正确性失败，保存首个异常行和该次 ASC。
- 用同轮干净 P3 计时配对 CANN，至少两轮交错。分别采独立设备时长和 Harness 的 per-core Occupancy/PipeTimeline。重点看最慢块、末波及等待是否缩短；在能取得数据时比较 MTE2/L2 流量。没有每核 trace 时只报告主核总时长，不由静态计数推出加速。
- P1–P8 同轮回归；P2 用原调度，P4/P5 的显式绑定和 P6–P8 的公开快路径继续可用。

回传 `ROUND_p64.md`、`RESULT.md`、八例原始 p50/p90 样本、P3 per-core trace 或路径、候选 SHA256、TileLang/CANN/设备号及产物版本。离线复现用 `../p49/lower.py SOURCE CASE OUT.asc`。

WSL 的 `wyl` 经 `/workspace/use_tilelang_main.sh` 使用 TileLang `b1950fcb`，P3 已生成 ASC，位于容器 `/tmp/indexer-p64/p64-P3.asc`。直接把条件映射嵌入索引时，`InsertSync` 报 AIV0/AIV1 的 MTE3 地址依赖；候选把映射存入显式标量后，在 WSL 完成 lowering。三路都按各自 block 计算同一映射，两路 AIV 的索引地址相差一行 512 个 int32。工作机版本的 lowering、精度和性能待验证。
