# 路线图

| 阶段 | 内容 | 完成条件 | 关联需求 |
| --- | --- | --- | --- |
| P0 prepare-environment | 绑定 162 环境，验证 tilelang main + torch_npu + 最小 bf16 GEMM | ENVIRONMENT.md + 探针证据 | R9 |
| P1 establish-baseline | 冻结 torch 参考、case、容限、计时协议；测 torch 分母 | BASELINE.md ready | R1,R4,R7,R8 |
| P2 port-baseline | 把 3.2 npuir kernel 改成 main API + V4.1 接口，完成精度与性能 | CANDIDATE/PORTING/PRECHECK/ANALYSIS_DATA | R1-R6 |
| P3 analysis/develop | 优化 prefill（block 尺寸、K 块裁剪、pipeline）与 decode 开销 | 逐 case 性能达标或记录差距 | R8 |
| P4 delivery | 汇总证据与复现说明 | DELIVERY.md | R10 |
