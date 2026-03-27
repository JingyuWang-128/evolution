# 遗传算法并行化设计文档总览

## 项目概述

本项目为并行算法课程结课设计，针对旅行商问题(TSP)的遗传算法(GA)进行系统性并行化设计与实现。

## 文档结构

```
parallel_outputs/
├── design/                    # 设计文档
│   ├── 00_overview.md         # 本文档：总览
│   ├── 01_master_slave_design.md    # Master-Slave模型设计
│   ├── 02_island_model_design.md    # 岛模型设计
│   ├── 03_async_island_design.md    # 异步岛模型设计
│   ├── 04_ga_sa_hybrid_parallel_design.md  # GA+SA混合并行设计
│   └── 05_performance_analysis.md   # 性能分析
├── code/                      # 代码实现
│   ├── parallel_ga_master_slave.py      # Master-Slave实现
│   ├── parallel_ga_island.py            # 岛模型实现
│   ├── parallel_ga_async_island.py      # 异步岛模型实现
│   └── parallel_ga_sa_hybrid.py         # GA+SA混合并行实现
└── tests/                     # 测试代码
    └── parallel_performance_test.py     # 性能测试框架
```

## 并行模型总览

### 1. Master-Slave模型
- **并行粒度**：细粒度（适应度评估级）
- **并行方式**：Numba `prange` 多线程
- **适用场景**：共享内存多核系统
- **通信开销**：极低（共享内存）
- **负载均衡**：静态分配，均匀负载

### 2. 岛模型（同步）
- **并行粒度**：粗粒度（子种群级）
- **并行方式**：Python多线程 + Numba `prange`
- **适用场景**：多核系统，需要维持多样性
- **通信开销**：低（周期性迁移）
- **负载均衡**：各岛独立，天然均衡

### 3. 异步岛模型
- **并行粒度**：粗粒度（子种群级）
- **并行方式**：Python多线程 + Numba `prange`
- **适用场景**：异构环境，广域网
- **通信开销**：低（非阻塞通信）
- **负载均衡**：自适应，无空闲等待

### 4. GA+SA混合并行
- **策略一**：岛内SA并行化
  - GA阶段：岛模型
  - SA阶段：多起点并行SA
- **策略二**：并行回火SA
  - GA阶段：串行/并行GA
  - SA阶段：多温度链并行回火

## 技术选型说明

### 为什么使用Numba的prange？

根据项目要求，必须使用Numba的`prange`进行并行循环，原因如下：

1. **绕过GIL限制**：Numba编译的函数释放GIL，实现真正的并行
2. **低开销**：`prange`使用OpenMP后端，线程管理高效
3. **易用性**：只需将`range`替换为`prange`
4. **与Python兼容**：可以无缝集成到Python代码中

### 多线程 vs 多进程

本项目**优先使用多线程**，原因：

1. **共享内存**：TSP的距离矩阵较大，多线程共享内存更高效
2. **通信开销**：多进程需要序列化/反序列化数据
3. **Numba支持**：`prange`天然支持多线程

多进程仅在以下情况考虑：
- 需要绕过Python GIL且Numba无法使用时
- 分布式多机环境

## 性能目标

### 加速比目标
- 2线程：≥1.8x
- 4线程：≥3.2x
- 8线程：≥5.5x

### 并行效率目标
- 典型测试案例下并行效率≥60%

### 可扩展性目标
- 支持最多16线程
- 支持最多8个岛

## 快速开始

### 运行Master-Slave并行GA
```bash
cd parallel_outputs/code
python parallel_ga_master_slave.py
```

### 运行岛模型并行GA
```bash
python parallel_ga_island.py
```

### 运行异步岛模型GA
```bash
python parallel_ga_async_island.py
```

### 运行GA+SA混合并行
```bash
python parallel_ga_sa_hybrid.py
```

### 运行性能测试
```bash
cd parallel_outputs/tests
python parallel_performance_test.py
```

## 算法对比

| 特性 | Master-Slave | 岛模型 | 异步岛模型 | GA+SA混合 |
|------|-------------|--------|-----------|----------|
| 并行粒度 | 细 | 粗 | 粗 | 混合 |
| 通信频率 | 每代 | 周期性 | 异步 | 阶段性 |
| 多样性维持 | 中 | 高 | 高 | 中 |
| 实现复杂度 | 低 | 中 | 高 | 高 |
| 适用规模 | 中小 | 大 | 大 | 中 |
| 加速比 | 3-5x | 4-8x | 4-8x | 3-6x |

## 参考文献

1. Cantu-Paz, E. (2000). Efficient and Accurate Parallel Genetic Algorithms. Springer.
2. Alba, E., & Tomassini, M. (2002). Parallelism and evolutionary algorithms. IEEE Trans. on Evolutionary Computation.
3. Eiben, A. E., & Smith, J. E. (2015). Introduction to Evolutionary Computing. Springer.
4. Numba Documentation: Parallel Acceleration

## 作者信息

- 课程：并行算法
- 项目：遗传算法并行化设计与实现
- 日期：2026年3月
