# p55 优先验证 P5/P7 的独立选择器

p54 同轮 `p50_hist_register` 精度通过 P1–P8。按 CANN/TileLang 的配对口径，P1 1.18×、P2 0.941×、P3 0.900×（四舍五入）、P4 1.05×、P5 0.807×、P6 0.914×、P7 0.886×、P8 0.918×。P5 是主要缺口，P7 距 0.9× 较近。以 p54 分母计算，P5 需要从 23.88 µs 降到 21.40 µs，P7 从 21.86 µs 降到约 21.52 µs。目标用同一设备的配对分母重新计算。

P1、P2/P3 的 score 与选择在同一个混合 kernel。P4–P8 的 score 混合核后仍有独立 top-k。p54 的 P3 PipeTimeline 中 AIC/AIV 活跃窗口广泛重叠，不能据此判断每一组 top-k 被遮蔽了多少。p54 展开版明显回退，双累加链中性，P1–P3 保留 p50 对照并全量回归。

## 候选

`p55_decode_lane_max` 把融合选择器已有的 max 规约写法移植到独立 top-k 的 UB 常驻分支。把每 64 列做一次向量横向 max 改成逐 lane 累加 max，整行结束时做一次横向规约。初值继续用 −1，屏蔽继续用 −inf。在有效分数有限时，两种方式取相同的最大值，首级直方图与后续阶段继续使用原逻辑。大于 32768 列的流式分支仍沿用原实现。

标准用例中 P5 每行 2048 列，横向规约理论上从 32 次变成 1 次；P7 每行 32768 列，从 512 次变成 1 次。这里计数来自生成代码的循环体。P5 是否兑现端到端收益，需要同时看 score、top-k、busy 和两核之间的间隔。

```bash
cd dsv41-indexer/todo/p55
OUT=$(mktemp -d /tmp/indexer-p55.XXXXXX)
python build.py "$OUT/sources"
for i in 5 7 1 2 3 4 6 8; do
    python ../p40/validate.py "$OUT/sources" "P$i" p50_hist_register p55_decode_lane_max \
        >"$OUT/P$i.log" 2>&1
done
for name in p50_hist_register p55_decode_lane_max; do
    python ../p52/tail_check.py "$OUT/sources/$name.py" >"$OUT/$name-ties.log" 2>&1
done
```

- P5/P7 优先对同批输入和同一设备测至少两轮。按实测 kernel 名和序号采完整调用原生 NPU trace，再采独立 top-k 的任务时间。P5 同报 16 batch 的 score 时间、top-k 时间、首末 span、活动区间并集和中间空档。P7 比较独立 top-k 耗时是否下降，并核对 P6/P8 同 shape 是否同向。
- 八例都回传独立精度、p50/p90、CANN 同轮分母和原始样本。P5 若仍低于 0.9×，用 fresh trace 判断余下差距主要在 score/top-k 本体还是 host/launch 间隙。保留设备争用和 507035 的单独记录。
- P3 保留 p54 的干净 PipeTimeline；如果再跑阶段采样，记录同一 core 的 Cube/Vector/WAIT 事件和该组阶段映射，避免把平均活跃区间当成跨组完全掩盖。

提交 `ROUND_p55.md`、`RESULT.md`、原始样本、source SHA256、TileLang/CANN/设备版本和 P5/P7 trace 路径。离线复现用 `../p50/lower_decode.py SOURCE CASE OUT.asc`。

WSL 的 `wyl` 容器经 `/workspace/use_tilelang_main.sh` 使用 TileLang `b1950fcb`，已生成 P5/P7 候选与 P7 对照 ASC，位于 `/tmp/indexer-p55`。两组候选的扫描循环内只见 `vmax(macc, x)`，单次 `vcmax(macc)` 位于循环之后。实际设备耗时与精度待测。
