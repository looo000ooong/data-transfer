# 节点结果：score 因果跳过 + topk 扫描收窄，P2 0.56→0.74，P3 0.48→0.63

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p36-develop
- node: develop
- operation: implement-and-validate
- task: 对话内（用户 todo.md 第 1/2/3 项）
- record_revision: 1
- status: completed
- accuracy_status: pass
- performance_status: measured
- regression_cause: none
- candidate_manifest: attempts/a2-topk-scan/CANDIDATE.py
<!-- /harness-metadata -->

## 1. score 因果跳过（A/B，score-only 中位 µs）

| case | dense | causal/vis | 变化 |
|---|---|---|---|
| P2 | 257.6 | 166.9 | −35.2% |
| P3 | 534.3 | 346.0 | −35.2% |

可见区 maxdiff=0。GEMM 任务 P2 512→320、P3 2048→1280（跳过 37.5%）。

msprof op（28 AIC 每块平均，µs）：

| case | aic | cube | mte1 | mte2 | fixpipe | aiv vec |
|---|---|---|---|---|---|---|
| P2 dense | 241.3 | 181.6 | 124.5 | 115.8 | 212.2 | 170.0 |
| P2 causal | 152.1 | 113.5 | 77.6 | 78.0 | 132.6 | 106.3 |
| P3 dense | 516.5 | 363.1 | 249.2 | 247.6 | 409.3 | 340.0 |
| P3 causal | 326.7 | 227.0 | 155.7 | 170.1 | 255.3 | 212.3 |

结论：skip 后瓶颈从 cube 转为 **fixpipe**。

## 2. topk 扫描收窄（A/B，中位 µs）

| case | 整行 | 64-lane | 变化 |
|---|---|---|---|
| P2 | 145.6 | 135.0 | −7.3% |
| P3 | 276.7 | 258.8 | −6.5% |
| P1 | 10.6 | 10.1 | 持平 |

正确性：cl=0/1/2/63/64/65/127/128/129/255/256/257/448/449/511/512/513/1023/2047/2048
全部 0 错行；P2/P3 全量 0 错行；n=32768 decode 0 错行。端到端 P2 抽样 10 行 0 错。

## 3. 修复的 bug

- **topk `cl<k` uint16 回绕**（既有）：`nk=uint16(cp-k)` 为负回绕，输出错误且不确定
  （P2 上两次运行 650/4096 行不同）。修复：恒等路径扩到 `n<=32768`，rank 阈值改
  `nvec*64-k`。
- **batched 补齐列**：`apply_mask=False` 时总是传逻辑长度；C=513 负分数下
  `padded_selected=0`。

## 4. 性能（P1–P8，amortized µs）

| case | base | p35 | p36 | ratio |
|---|---|---|---|---|
| P1 | 21.3 | 25.6 | 28.4–30.3 | 0.70–0.75 |
| P2 | 216.8 | 387.8 | 293.5 | **0.74** |
| P3 | 396.7 | 821.8 | 632.6 | **0.63** |
| P4 | 18.2–21.1 | 27.2 | 22.7–23.5 | 0.77–0.93 |
| P5 | 18.9–24.7 | 25.5 | 25.5–27.5 | 0.74–0.90 |
| P6 | 20.8–28.0 | 24.8 | 24.2–34.2 | 0.61–1.16 |
| P7 | 20.0–22.1 | 26.0 | 23.1–23.3 | 0.86–0.96 |
| P8 | 19.5–19.7 | 26.7 | 22.3–22.7 | 0.86–0.89 |

P1 摊销 A/B：p35 24.4 vs p36 25.0µs（噪声）。P6 单次噪声大，中位约 0.87。

## 5. 下一步（已写入 TODO.md）

1. score epilogue/fixpipe 与下一 K tile 重叠（当前 AIC 瓶颈）。
2. topk 行间双缓冲（copy-only 42/67µs）。
3. 负分数行（`max<0` 时直方图反序）。
4. score+topk 融合（大工程）。
