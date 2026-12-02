# p59 测试可复用的显式 decode 绑定

p58 正式入口 P4 22.07 → 19.94 µs，P5 24.08 → 19.00 µs，八例正确性与 P4/P5 输出所有权、实时 lengths 全过，保留为公开入口对照。单次同批原生 trace 中，TileLang 的公开入口两段合计 P4 6.229、P5 10.430 µs；CANN 各为单个 `LightningIndexerV2` 任务，9.279/11.510 µs。设备任务时间与整次普通调用的延迟是不同口径。p58 同脚本中公开入口与提前绑定相差约 7.15/5.12 µs，优先测能否把这部分移到调用之前。P5 的两种采集里 CANN 分母 14.10 与 16.19 µs，交付判断使用同脚本同设备的配对样本。

## 候选和适用条件

`p59_prepared` 追加 `prepare_short_decode(q, keys, weights, lengths)`。它一次性绑定 P4/P5 的输入视图和两条 p58 JIT handle，返回可重复调用的函数。每次调用分配独立的 logits、indices、values。输入存储稳定时允许原地更新内容，若替换输入存储、shape 或布局，需要重新绑定。默认公开入口保留 p58。这个入口是调用方显式选择的实验，不把输入引用放入全局缓存。

```bash
cd dsv41-indexer/todo/p59
OUT=$(mktemp -d /tmp/indexer-p59.XXXXXX)
python build.py "$OUT/sources"
for i in 4 5 1 2 3 6 7 8; do
    python ../p40/validate.py "$OUT/sources" "P$i" p58_decode_fast p59_prepared \
        >"$OUT/P$i.log" 2>&1
done
for case in P4 P5; do
    python measure_prepared.py "$OUT/sources/p59_prepared.py" "$case" >"$OUT/$case-prepared.log" 2>&1
done
```

- P4/P5 使用相同 NPU 输入交错比较公开入口、显式绑定和 CANN。绑定、metadata 准备和 JIT 预热在稳态计时之外。若业务不能重用输入存储，另报每次构造绑定的代价，避免把稳态速度当成一次性调用速度。
- 先验证独立精度、输出不互相覆盖和原地修改 lengths 生效。总体仍报告 P1–P8 独立精度与普通入口的配对 p50/p90。设备工作保持同两段，若绑定未兑现收益，复查 CPU 分配、返回视图及提交空档，不追加新设备调度候选。
- WSL 的 TileLang `b1950fcb` 以 CPU 张量和替代 kernel 验证了 P4/P5 的输出形状、输入内容实时更新、独立输出存储及拒绝错误 lengths dtype。设备 kernel 延续 p58，NPU 精度和延迟需要上板回传。

回传 `ROUND_p59.md`、`RESULT.md`、所有原始样本、源码 SHA256、设备/CANN/TileLang 版本，以及实际调用能否稳定复用输入布局和存储。
