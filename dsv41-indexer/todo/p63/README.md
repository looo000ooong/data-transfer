# p63 测选择器中间量写回和 refinement 除法

p62 将 lengths 从 256B 缩到 32B 后，P3 精度通过，但三轮平均 440.06 → 446.29 µs。其主核单次 433.09 → 438.20 µs，而 `BroadcastTo` 只省 0.20 µs。继续用 p60 的原打包。p62 报告的 0.888× 属于候选；以同轮 396.11/440.06 比较，**p60 对照约 0.900×**，仍需重复采样确认已稳定越过门槛。CANN 单次主核约 360.67 µs，提示下一个性能假设应围绕主核计算与等待。

## 两个独立候选

| 变体 | 变化 | 风险与证据 |
|---|---|---|
| `p63_no_hi_store` | 去掉初始 bin search 与 refinement 写入的 `hi_ub`，以及只为该写回作的 refinement `hi` 加法。首级用来计算 span 的上界仍参与运算 | 两个 selector 中都没有对 `hi_ub` 的读取。仍须核对 UB 布局变化后的实际设备表现 |
| `p63_refine_mul_scale` | 每层 refinement 把 `127 / step` 改为 `127 * iv`，其中 `step=1/iv` 仍保留给下界更新；预计每层少一次 SIMD 除法 | 浮点舍入次序变化，必须用原容差验证。先确认接近阈值和并列的输入，失败则保留首个失败输入、控制组结果及 ASC |

两条候选各自从 p60 出发，修改 fused 及独立 selector，P1 专用核与短/长 decode 的公开分派都保持。P3 先测主混合核，P6–P8 同时检查独立 top-k。不要从除法次数直接推算整核提速。

```bash
cd dsv41-indexer/todo/p63
OUT=$(mktemp -d /tmp/indexer-p63.XXXXXX)
python build.py "$OUT/sources"
for name in p63_no_hi_store p63_refine_mul_scale; do
    for i in 3 2 6 7 8 1 4 5; do
        python ../p40/validate.py "$OUT/sources" "P$i" p60_long_decode_fast "$name" \
            >"$OUT/P$i-$name.log" 2>&1
    done
    for case in P2 P3; do
        python ../p49/edge.py "$OUT/sources/$name.py" "$case" >"$OUT/$case-$name-edge.log" 2>&1
    done
done
for name in p60_long_decode_fast p63_no_hi_store p63_refine_mul_scale; do
    python near_ties.py "$OUT/sources/$name.py" >"$OUT/$name-near-ties.log" 2>&1
done
```

- P3 用同设备交错复测并配对 CANN，报告普通调用、主核设备时长及 BroadcastTo。P2 与 P1/P4–P8 都回传独立精度和普通延迟。P6–P8 若有稳定变化，单独核对 top-k 的设备时长。
- 记录 near ties 结果和长 decode 对照。若控制组本身在特制分布上失败，保留输入、首错与两版差异。任何新精度回退都不能以延迟改善覆盖。
- 源码、原始 p50/p90 样本、TileLang/CANN/设备版本、候选 SHA256 和同轮 ASC/trace 路径一起写入 `ROUND_p63.md` 和 `RESULT.md`。

WSL 的 `wyl` 经 `/workspace/use_tilelang_main.sh` 使用 TileLang `b1950fcb`。已生成两条候选的 P3 ASC 及乘法候选的 P6 ASC，位于容器 `/tmp/indexer-p63/`。P3 两路 AIV 和 P6 的 `ivn` 均变为 `vmuls(iv, 127)`，P3 无上界写回版不再生成上界 UB store。950PR 精度和收益待测。
