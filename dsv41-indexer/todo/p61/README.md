# p61 将 P2/P3 的组可见长度判定移出 K tile 循环

p60 的长 decode 在同轮把 P6/P7/P8 分别降到 19.31、19.25、19.39 µs，均超过 CANN 的 1.0×，精度和回退测试通过。以 p60 为公开入口对照并保留 p59 显式 P4/P5 绑定。P3 是本轮唯一低于 0.9× 的点，440.60 µs 对 395.38 µs，按同轮分母需减少约 1.29 µs。正式判定仍用同设备重复测量。

## 候选

`p61_group_max` 把融合 score 的四条 lengths 读取和求最大值移到每组 K 迭代之前，只在循环内比较当前 tile 起点和组最大值。对照的 ASC 在 K tile 循环内用四个 GM 长度进行比较。候选仍以实际传入的 lengths 为准，仍用同样的组级 skip、score 和 selector。期望减少 AIC/AIV 上重复的 GM 标量读及分支准备，是否缩短等待需要实际 trace。单个 group 中的 lengths 在一次 kernel 调用期间按同一份输入使用，组划分、跨组同步和 top-k 均沿用 p60。

```bash
cd dsv41-indexer/todo/p61
OUT=$(mktemp -d /tmp/indexer-p61.XXXXXX)
python build.py "$OUT/sources"
for i in 3 2 1 4 5 6 7 8; do
    python ../p40/validate.py "$OUT/sources" "P$i" p60_long_decode_fast p61_group_max \
        >"$OUT/P$i.log" 2>&1
done
for case in P2 P3; do
    for name in p60_long_decode_fast p61_group_max; do
        python ../p49/edge.py "$OUT/sources/$name.py" "$case" >"$OUT/$case-$name-edge.log" 2>&1
    done
done
```

- P2/P3 优先，确认相邻 lengths 不同、原地更新、块边界和 batch 边界的精度。比较同轮 P3 两组以上交错样本以及独立混合核设备时长。若新的源代码在当前工具链上改变同步或 lowering 报错，保留首错、完整 ASC 和失败组，不依据 WSL 结果晋升。
- 带 profiler 的两份 P3 trace 分开采集。核对相同 shape 仍执行相同 GEMM/score tiles，AIC/AIV 的 wait、活跃区间和设备混合核时长是否同向。若工具不能完整采集，保留覆盖和截断记录。
- P1–P8 都回传独立精度、p50/p90 和 CANN 分母。P4/P5 的公开入口和 P6–P8 长 decode 均须保住已有收益。原有 p59 显式接口继续可用。

回传 `ROUND_p61.md`、`RESULT.md`、原始样本、候选 SHA256、TileLang/CANN/设备身份与 trace 路径。离线复现用 `../p49/lower.py SOURCE CASE OUT.asc`。

WSL 的 `wyl` 经 `/workspace/use_tilelang_main.sh` 使用 TileLang `b1950fcb`，已生成候选 P2/P3 和对照 P3 的 ASC，位于容器 `/tmp/indexer-p61/`。P3 的 AIC 和两路 AIV 均在 `kt` 循环前从 GM 读四个长度并赋给 `group_max`，循环体只比较 `kt * 512 < group_max`。候选与对照生成的 K tile 循环上界均为 4。实际 950PR 精度和时延等待验证。
