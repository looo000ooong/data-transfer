# PRECHECK

- candidate: C1
- environment: ubuntu162-ascend950pr r1，卡 3

| 检查 | 结果 | 证据 |
| --- | --- | --- |
| C1 导入/API | passed | `import tilelang.ascend.language` |
| C2 lowering/编译 | passed | test_small.log / test_full.log |
| C3 上板精度 | passed | 12/12 case，max_abs ≤ 6.1e-5 |
| C4 上板性能 | passed（已采集） | test_full.log |
