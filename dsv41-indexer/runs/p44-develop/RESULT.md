# p44 RESULT — 分形状验证融合收益

工作机 162，TileLang f31c019d，ASCEND_RT_VISIBLE_DEVICES=3。

## 结论

1. P1 恒等输出未落地：
   - torch 版 `arange + where` 精度 pass，但 46.53 µs（hybrid 25.98 µs，慢 79%）。
   - TileLang 恒等 kernel 撞 `ScalarDcacheBypass` 向量 store / SIMD_VF 禁 GM 访问；
     真正的 in-kernel 写索引还需要 `sid` 感知的列分片，本轮未继续。
2. P4/P5 短 decode 融合不可行：
   - P4（B=1,S=1）launch 失败 `argsSize is invalid (0)`；
   - P5（B=16,S=1）结果全错（512/512 mismatch，max abs 96.3）。
   - 原因：`_fused_kernel` 假设 `rows_per_tile=qg*gpt` 且 `rows_per_batch>1`。
3. P2/P3 保留 M-split UB（237.62 / 459.81 µs），P6–P8 保留长 decode 分片。
4. 设备时间未采完：msprof 可运行，但 MSTX 未绑定；`--launch-count=1` 命中
   预处理 Cast kernel；`--kernel-name=main_kernel` 未命中；10 launch 超时。

## 统一候选（p43 hybrid）性能比

| P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 |
|---|---|---|---|---|---|---|---|
| 0.82 | 0.91 | 0.88 | 0.91 | 1.00 | 0.90 | 0.95 | 0.91 |

## 产物

- `sources/`：hybrid_p1ident.py、hybrid_p1ident2.py、hybrid_allfused.py
- `raw/`：P1 恒等日志、P4/P5 融合日志、msprof 日志、P2-diag-opbasicinfo.csv
