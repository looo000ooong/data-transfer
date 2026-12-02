# p62 复测 32B 对齐的 prefill lengths 打包

p61 将组级 lengths 判定移出 K 循环，P2/P3 精度全过，但 P3 端到端 439.85 → 442.02 µs，单次 trace 的混合核 435.32 → 437.33 µs。继续以 p60 为对照。按 p61 同轮 CANN 394.97 µs，p60 的 P3 为 0.898×，距 0.9× 约 1.0 µs。

P3 的两个 p61 trace 中仍各有一条 lengths `BroadcastTo`，约 4 µs。p62 把已在 p46 通过精度的紧凑打包移植到 p60，只将每行长度从 64 个 int32 改为 8 个。仍保留每行独立的 32B 对齐段、host 打包、原始 `cl`、同一 AIV 行映射、选择器及 score。p46 在较早 p43 对照上实测 P2 −0.49%、P3 −0.57%，这只是 p60 复测的依据。p49 的 4B 直接路径精度失败，也不拿它当候选。

```bash
cd dsv41-indexer/todo/p62
OUT=$(mktemp -d /tmp/indexer-p62.XXXXXX)
python build.py "$OUT/sources"
for i in 3 2 1 4 5 6 7 8; do
    python ../p40/validate.py "$OUT/sources" "P$i" p60_long_decode_fast p62_compact_lengths \
        >"$OUT/P$i.log" 2>&1
done
for case in P2 P3; do
    for name in p60_long_decode_fast p62_compact_lengths; do
        python ../p49/edge.py "$OUT/sources/$name.py" "$case" >"$OUT/$case-$name-edge.log" 2>&1
    done
done
```

- P2/P3 检查两路 AIV 相邻行不同、原地更新 lengths、64 与 K=512 的边界。对照在同设备上至少交错两轮，保留每个样本和同批 CANN 分母。
- P3 重点拆 `BroadcastTo` 设备时长、混合核设备时长与完整调用时间，记录 AIC/AIV 的真实任务名与区间。候选仍有 BroadcastTo，这轮比较这一步的设备开销和 UB 搬运粒度。对单次 profiler 的 span 与普通延迟分别报告。
- P1 与 P4–P8 同轮全量精度和性能回归。P3 达 0.9× 与否用同轮分母和重复样本判断，不能用 p46 历史差值替代。

回传 `ROUND_p62.md`、`RESULT.md`、P1–P8 原始样本、P2/P3 edge、TileLang/CANN/设备身份、source SHA256、P3 两版 trace 和 ASC。离线复现用 `../p49/lower.py SOURCE CASE OUT.asc`。

WSL 的 `wyl` 经 `/workspace/use_tilelang_main.sh` 使用 TileLang `b1950fcb`，已生成 P2/P3 的 ASC，位于容器 `/tmp/indexer-p62/`。两个核的 AIV 每路使用 32B `asc_copy_gm2ub_align`，另一条 AIV 的源偏移为 8 个 int32，对应相邻行。实际 950PR 精度及耗时待验证。
