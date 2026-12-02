# p58 将短 decode 的绑定优化接入正式入口

p57 的独立精度全过。P4 普通入口 21.57 µs，提前绑定 12.83 µs，复用缓冲 7.47 µs；P5 分别为 22.99、12.99、10.00 µs。单次 trace 三种路径均是同样两段设备 kernel，且设备时长接近。由此可以确认 host 调用仍有明显余量。本轮先试保持默认输出所有权的公开入口优化，实际收益需重新测量，因为正式入口每次还要检查输入并构造视图。

## 候选与覆盖

`p58_decode_fast` 从验证过的 p50 源生成。P4 `B=1、S=1、C=2048、topk=512` 及 P5 `B=16、S=1、C=2048、topk=512` 的连续 bf16 输入、fp32 权重、int32 lengths 在默认 mask、offset=0 时进入新分派。缓存按 batch 和 device 记录已绑定的 score 与 selector JIT handle。每次仍分配新的 logits、indices、values，以调用方当次的 lengths 写结果。其余输入形状、布局、dtype、offset、mask 都沿用原入口。这一轮使用原 256 列 score 与独立 top-k，设备调度维持一致。

WSL `wyl` 的 TileLang `b1950fcb` 上，仍沿用 p57 已核对的两套设备生成代码。另用 CPU 张量和替代的 kernel 调用验证 P4/P5 分派分别只绑定一次、原地修改 lengths 能传到下一次、旧输出继续持有时新输出仍独立、Python int 和 offset 会回到原入口。替代调用只验证包装逻辑，上板精度及延迟必须实测。

```bash
cd dsv41-indexer/todo/p58
OUT=$(mktemp -d /tmp/indexer-p58.XXXXXX)
python build.py "$OUT/sources"
for i in 4 5 1 2 3 6 7 8; do
    python ../p40/validate.py "$OUT/sources" "P$i" p50_hist_register p58_decode_fast \
        >"$OUT/P$i.log" 2>&1
done
for case in P4 P5; do
    for name in p50_hist_register p58_decode_fast; do
        python check_outputs.py "$OUT/sources/$name.py" "$case" >"$OUT/$case-$name-contract.log" 2>&1
    done
    python ../p57/decode_submit.py "$OUT/sources/p58_decode_fast.py" "$case" \
        --compare-cann --trace-dir "$OUT/$case-trace" >"$OUT/$case-trace.log" 2>&1
done
```

- P4/P5 主要指标是同轮公开入口的 p50/p90 和原始样本。区分首次 JIT 和预热后稳态。同一设备再跑一次并回传精度、输出独立性和 lengths 原地更新。单次 profiler trace 验证正式入口仍是两段，以及 CANN 的实际设备任务和提交位置。
- p57 的回传只有三条 TileLang 路径的六份 trace，仓内未见 CANN trace。p58 特别保留执行时脚本路径、`--compare-cann` 和 CANN 版本。如果 CANN 采集工具失败，保存首错与能取得的设备任务。P1–P8 都保留独立精度、同轮 p50/p90 和 CANN 分母。
- 若正式入口已经接近 bound 的时延，后续再按调用方所有权单独评估外部 workspace 接口。若公开入口的绝对时延没有兑现，对照 bound/reused 与 CPU 活动查剩余分派、视图和分配成本。

回传 `ROUND_p58.md`、`RESULT.md`、源 SHA256、P1–P8 全量样本、P4/P5 语义检查、收集的 trace 或路径、设备和 TileLang/CANN 版本。
