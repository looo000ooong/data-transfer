# p71 用相同 P1 输入复测 p70 合并版

当前最优为 `p70_p2_n256`。P2 较 p69 快 4.7%–5.0%，P3 保留 p69 的 N256。合并实验 `p70_p2_n256_stage3` 保留 P2 收益，并进一步改善 P3 约 1%。旧 P1 实验出现约 70% 回退，比较时两版收到的 K 形状不同。

`todo/p40/validate.py` 用构建名决定 P1 是否传原始的 256 个 key。合并名此前未登记，实际进了补齐到 512 的分支。合并版的 P1 专用入口要求 K 为 `(256, 128)`，与当前最优的入口一模一样，因此旧 P1 数据比较了不同的 dispatch。p71 补齐登记，用 p70 回传的原始源码复测。

## 上板步骤

```bash
cd dsv41-indexer
SRC=runs/p70-develop/sources
OUT=$(mktemp -d /tmp/indexer-p71.XXXXXX)
base=p70_p2_n256
merged=p70_p2_n256_stage3

python todo/p40/validate.py "$SRC" P1 "$base" "$merged" >"$OUT/P1-a.log" 2>&1
python todo/p40/validate.py "$SRC" P1 "$merged" "$base" >"$OUT/P1-b.log" 2>&1
```

先回看两轮 P1 的精度和原始 p50/p90。若仍出现同量级回退，保留日志和设备号，暂停合并版晋升。此时核对两版是否都实际进 P1 专用入口。若 P1 恢复到配对对照水平，再跑以下各例。

```bash
for i in 2 3 4 5 6 7 8; do
    python todo/p40/validate.py "$SRC" "P$i" "$base" "$merged" >"$OUT/P$i.log" 2>&1
done
for case_id in P2 P3; do
    python todo/p49/edge.py "$SRC/$merged.py" "$case_id" \
        --extra-edges 127 128 129 255 256 257 >"$OUT/$case_id-edge.log" 2>&1
done
```

回传八例精度、同轮 p50/p90、P1 两轮原始样本、P2/P3 边界以及工具链与设备。确认 P2 收益保留、P3 小幅收益仍在，且 P1/P4–P8 无回退后再晋升合并版。工作机只跑普通计时和精度，本轮无需补跑仿真。
