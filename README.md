# TSP 并行遗传算法优化框架

本项目是并行算法课程的结课设计，实现了遗传算法(GA)及其与模拟退火(SA)混合算法的多种并行化方案，用于求解旅行商问题(TSP)。

## 项目概述

本项目包含完整的基线算法实现和多种并行化设计方案：
- **基线算法**: 纯GA、GA+SA混合算法
- **并行模型**: Master-Slave模型、岛模型、异步岛模型
- **混合并行**: GA+SA的异步岛并行化 + 两种SA并行策略（岛内并行化、并行退火）

## 目录结构

### 核心算法文件
| 文件 | 说明 |
|------|------|
| `tsp_ga_core.py` | GA/SA核心算法库，包含所有基础算子实现（选择、交叉、变异、适应度评估等） |
| `tsp_baselines.py` | 基线算法实现：纯GA (PureGABaseline) 和 GA+SA混合 (GASAHybridBaseline) |
| `tsp_benchmark_framework.py` | 基线测试框架，支持多数据集、多种子、参数扫描等 |
| `run_baseline_report.py` | 基线测试入口，运行完整基线对比实验 |
| `ga_tsp_serial.py` | 最小化演示脚本，快速验证算法正确性 |
| `ga_tsp_gif.py` | 可视化入口，生成GA优化过程的GIF动画 |

### 并行算法实现 (`parallel/code/`)
| 文件 | 说明 |
|------|------|
| `parallel_ga_master_slave.py` | Master-Slave并行GA模型，主进程管理种群，从进程并行评估适应度 |
| `parallel_ga_island.py` | 岛模型并行GA，多岛独立进化，定期迁移最优解 |
| `parallel_ga_async_island.py` | 异步岛模型并行GA，非阻塞迁移，提高资源利用率 |
| `parallel_ga_sa_async4_intra.py` | GA+SA异步4岛 + 岛内SA并行化，每个岛独立运行SA |
| `parallel_ga_sa_async4_tempering.py` | GA+SA异步4岛 + 并行退火SA，岛间按温度交换解 |
| `parallel_ga_sa_async8_intra.py` | GA+SA异步8岛 + 岛内SA并行化 |
| `parallel_ga_sa_async8_tempering.py` | GA+SA异步8岛 + 并行退火SA |

### 并行算法设计文档 (`parallel/design/`)
| 文件 | 说明 |
|------|------|
| `00_overview.md` | 并行算法设计总览 |
| `01_master_slave_design.md` | Master-Slave模型设计文档 |
| `02_island_model_design.md` | 岛模型设计文档 |
| `03_async_island_design.md` | 异步岛模型设计文档 |
| `04_ga_sa_hybrid_parallel_design.md` | GA+SA混合并行设计文档 |
| `05_performance_analysis.md` | 性能分析报告 |


### 测试与结果
| 文件/目录 | 说明 |
|-----------|------|
| `parallel_full_benchmark.py` | **全量并行测试框架**，测试所有GA和GA+SA模型，生成完整报告和可视化 |
| `parallel_outputs/` | 全量测试结果输出目录 |
| `parallel_delivery/` | 并行算法交付物目录，包含整理后的图表和报告 |
| `baseline_delivery/` | 基线算法交付物目录 |

## 快速开始

### 1. 运行基线测试
```bash
# 完整基线对比实验
python run_baseline_report.py

# 自定义数据集和种子
python tsp_benchmark_framework.py --datasets berlin52 st70 --seeds 0 1 2
```

### 2. 运行全量并行测试
```bash
# 测试所有并行模型（13个模型 × 5个数据集 × 5次运行 = 325次测试）
python parallel_full_benchmark.py

# 自定义参数
python parallel_full_benchmark.py --datasets berlin52 eil51 --seeds 0 1 2 --generations 200
```

### 3. 快速演示
```bash
# 最小化演示
python ga_tsp_serial.py

# 生成优化过程GIF
python ga_tsp_gif.py
```

## 输出目录结构

### 基线测试输出 (`outputs/`)
```
outputs/<run_name>_<timestamp>/
├── metadata/
│   └── run_manifest.json          # 运行配置元数据
├── records/
│   ├── results.csv                # CSV格式结果
│   └── results.jsonl              # JSONL格式结果
├── summary/
│   ├── summary.json               # 汇总统计
│   └── summary.csv
├── artifacts/
│   ├── convergence/               # 收敛曲线图
│   └── routes/                    # 最佳路线可视化图
```

### 并行测试输出 (`parallel_outputs/`)
```
parallel_outputs/
├── records/
│   ├── results.csv                # 所有测试结果
│   └── results.json               # JSON格式结果
├── artifacts/
│   ├── convergence/               # 收敛曲线图（按数据集）
│   ├── parallel_metrics/          # 并行专用指标图（加速比、效率等）
│   └── routes/                    # 最佳路线可视化图（325张）
└── summary/                       # 汇总数据
```

### 并行算法交付物 (`parallel_delivery/`)
```
parallel_delivery/
├── reports/
│   └── parallel_benchmark_report.md   # 完整测试报告
├── figures/                           # 核心图表
└── parallel_analysis/                 # 并行指标分析图表
    ├── speedup_*.png                  # 加速比分析
    ├── efficiency_*.png               # 并行效率分析
    └── scalability_analysis.png       # 可扩展性分析
```

## 核心算法接口

### 基线算法
```python
# 纯GA
from tsp_baselines import PureGABaseline
ga = PureGABaseline(config, generations=200)
result = ga.run(dist_matrix)

# GA+SA混合
from tsp_baselines import GASAHybridBaseline
ga_sa = GASAHybridBaseline(ga_config, sa_config, generations=200)
result = ga_sa.run(dist_matrix)
```

### 并行算法
```python
# Master-Slave模型
from parallel.code.parallel_ga_master_slave import MasterSlaveParallelGA, ParallelGAConfig
ga = MasterSlaveParallelGA(config)
result = ga.run(dist_matrix, generations=200)

# 岛模型
from parallel.code.parallel_ga_island import IslandModelParallelGA, IslandModelConfig
ga = IslandModelParallelGA(config)
result = ga.run(dist_matrix, generations=200)

# GA+SA异步岛模型
from parallel.code.parallel_ga_sa_async4_intra import AsyncIslandGASA, GASAAsync4IntraConfig
ga = AsyncIslandGASA(config)
result = ga.run(dist_matrix, generations=200)
```

## 关键技术特点

### 并行化策略
1. **Master-Slave模型**: 种群管理串行，适应度评估并行（Numba prange）
2. **岛模型**: 多子种群独立进化，定期迁移保持多样性
3. **异步岛模型**: 非阻塞通信，提高CPU利用率
4. **GA+SA混合并行**: 异步岛模型 + SA并行化（岛内并行/并行退火）

### 性能优化
- 使用Numba的`@njit(parallel=True)`和`prange`实现并行循环
- 避免Python GIL限制，实现真正的并行计算
- 针对Windows平台优化多进程启动方式

### 测试覆盖
- **5个标准TSP数据集**: berlin52, eil51, st70, kroA100, pr124
- **13个算法模型**: 2个基线 + 8个GA并行模型 + 4个GA+SA并行模型
- **5次独立运行**: 消除随机误差，取平均值
- **325张路线可视化图**: 每个测试用例生成最佳路线可视化

## 主要实验结果

### GA模型加速比（berlin52数据集）
| 模型 | 加速比 | 解质量 |
|------|--------|--------|
| GA_AsyncIsland_8 | **1.92x** | 较差 |
| GA_Island_2 | 1.16x | **更好** |
| GA_MasterSlave | 1.08x | 持平 |

### GA+SA模型加速比（berlin52数据集）
| 模型 | 加速比 | 解质量 |
|------|--------|--------|
| GASA_Async8_Intra | **1.10x** | 接近基线 |
| GASA_Async4_Tempering | 1.08x | 接近基线 |

完整结果见 `parallel_delivery/reports/parallel_benchmark_report.md`

## 依赖环境

```bash
# 核心依赖
numpy>=1.21.0
matplotlib>=3.5.0
numba>=0.56.0

# 可选依赖（用于GIF生成）
pillow>=9.0.0
```

## 作者与课程信息

- **课程**: 并行算法
- **项目类型**: 结课设计
- **实现内容**: 遗传算法并行化设计与实现
- **技术栈**: Python, Numba, NumPy, Matplotlib

## 许可证

本项目仅供学习和研究使用。
