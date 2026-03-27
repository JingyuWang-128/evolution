# 并行算法全量测试报告

**测试时间**: 2026-03-27 18:22:46
**测试配置**: 5次独立运行，200代

## 测试结果汇总

| 模型 | 数据集 | 平均最优距离 | 平均时间(s) | 加速比 |
|------|--------|-------------|------------|--------|
| GASA_Async4_Intra | berlin52 | 7618.35 | 6.963 | 1.12x |
| GASA_Async4_Tempering | berlin52 | 7618.35 | 6.953 | 1.12x |
| GASA_Async8_Intra | berlin52 | 7690.86 | 6.844 | 1.14x |
| GASA_Async8_Tempering | berlin52 | 7690.86 | 6.836 | 1.14x |
| GASA_Baseline | berlin52 | 7544.37 | 7.803 | 1.00x |
| GA_AsyncIsland_2 | berlin52 | 10488.54 | 2.152 | 0.48x |
| GA_AsyncIsland_4 | berlin52 | 11604.96 | 1.107 | 0.92x |
| GA_AsyncIsland_8 | berlin52 | 14205.66 | 0.545 | 1.87x |
| GA_Baseline | berlin52 | 12718.98 | 1.022 | 1.00x |
| GA_Island_2 | berlin52 | 11932.23 | 0.860 | 1.19x |
| GA_Island_4 | berlin52 | 12235.70 | 0.892 | 1.15x |
| GA_Island_8 | berlin52 | 14251.29 | 0.875 | 1.17x |
| GA_MasterSlave | berlin52 | 12718.98 | 0.961 | 1.06x |
| GASA_Async4_Intra | eil51 | 439.03 | 6.829 | 1.12x |
| GASA_Async4_Tempering | eil51 | 439.03 | 6.822 | 1.13x |
| GASA_Async8_Intra | eil51 | 439.44 | 6.710 | 1.14x |
| GASA_Async8_Tempering | eil51 | 439.44 | 6.758 | 1.14x |
| GASA_Baseline | eil51 | 438.03 | 7.677 | 1.00x |
| GA_AsyncIsland_2 | eil51 | 604.98 | 2.101 | 0.49x |
| GA_AsyncIsland_4 | eil51 | 687.07 | 1.106 | 0.94x |
| GA_AsyncIsland_8 | eil51 | 816.76 | 0.528 | 1.97x |
| GA_Baseline | eil51 | 743.32 | 1.039 | 1.00x |
| GA_Island_2 | eil51 | 668.32 | 0.844 | 1.23x |
| GA_Island_4 | eil51 | 661.80 | 0.866 | 1.20x |
| GA_Island_8 | eil51 | 786.95 | 0.864 | 1.20x |
| GA_MasterSlave | eil51 | 743.32 | 0.844 | 1.23x |
| GASA_Async4_Intra | kroA100 | 21930.67 | 11.880 | 1.17x |
| GASA_Async4_Tempering | kroA100 | 21930.67 | 11.980 | 1.16x |
| GASA_Async8_Intra | kroA100 | 21949.89 | 11.631 | 1.19x |
| GASA_Async8_Tempering | kroA100 | 21949.89 | 11.592 | 1.20x |
| GASA_Baseline | kroA100 | 21561.32 | 13.857 | 1.00x |
| GA_AsyncIsland_2 | kroA100 | 53201.23 | 5.508 | 0.46x |
| GA_AsyncIsland_4 | kroA100 | 63813.19 | 2.809 | 0.90x |
| GA_AsyncIsland_8 | kroA100 | 84414.14 | 1.371 | 1.84x |
| GA_Baseline | kroA100 | 82808.80 | 2.527 | 1.00x |
| GA_Island_2 | kroA100 | 65557.89 | 2.209 | 1.14x |
| GA_Island_4 | kroA100 | 73918.76 | 2.260 | 1.12x |
| GA_Island_8 | kroA100 | 87810.16 | 2.186 | 1.16x |
| GA_MasterSlave | kroA100 | 82808.80 | 2.217 | 1.14x |
| GASA_Async4_Intra | pr124 | 59940.18 | 14.679 | 1.18x |
| GASA_Async4_Tempering | pr124 | 59940.18 | 14.628 | 1.19x |
| GASA_Async8_Intra | pr124 | 60782.33 | 14.282 | 1.21x |
| GASA_Async8_Tempering | pr124 | 60782.33 | 14.294 | 1.21x |
| GASA_Baseline | pr124 | 60162.04 | 17.338 | 1.00x |
| GA_AsyncIsland_2 | pr124 | 217655.83 | 7.872 | 0.45x |
| GA_AsyncIsland_4 | pr124 | 257308.02 | 4.032 | 0.87x |
| GA_AsyncIsland_8 | pr124 | 344310.20 | 1.943 | 1.81x |
| GA_Baseline | pr124 | 354030.70 | 3.523 | 1.00x |
| GA_Island_2 | pr124 | 280690.35 | 3.172 | 1.11x |
| GA_Island_4 | pr124 | 298223.10 | 3.251 | 1.08x |
| GA_Island_8 | pr124 | 371918.80 | 3.105 | 1.13x |
| GA_MasterSlave | pr124 | 354030.70 | 3.126 | 1.13x |
| GASA_Async4_Intra | st70 | 688.06 | 8.886 | 1.13x |
| GASA_Async4_Tempering | st70 | 688.06 | 8.986 | 1.12x |
| GASA_Async8_Intra | st70 | 696.35 | 8.776 | 1.15x |
| GASA_Async8_Tempering | st70 | 696.35 | 8.717 | 1.15x |
| GASA_Baseline | st70 | 690.20 | 10.058 | 1.00x |
| GA_AsyncIsland_2 | st70 | 1173.94 | 3.209 | 0.48x |
| GA_AsyncIsland_4 | st70 | 1375.60 | 1.665 | 0.92x |
| GA_AsyncIsland_8 | st70 | 1698.79 | 0.796 | 1.92x |
| GA_Baseline | st70 | 1722.24 | 1.528 | 1.00x |
| GA_Island_2 | st70 | 1451.56 | 1.283 | 1.19x |
| GA_Island_4 | st70 | 1520.57 | 1.341 | 1.14x |
| GA_Island_8 | st70 | 1779.05 | 1.298 | 1.18x |
| GA_MasterSlave | st70 | 1722.24 | 1.267 | 1.21x |

## 关键发现

1. **加速比分析**: 并行模型相比基线模型的性能提升
2. **解质量分析**: 各模型找到的最优解质量对比
3. **可扩展性**: 随着问题规模增大，并行效率的变化
