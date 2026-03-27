# TSP 串行 Baseline 交付说明

## 项目定位

本目录用于交付当前项目在**不做任何并行优化**前的串行 baseline 结果，目标是为后续并行算法优化提供可靠对照组。

完整原始运行结果来自:

- `outputs/baseline_full_20260326_195429`

本交付目录只保留了适合汇报、交接和复现实验的关键内容。

## 目录结构

```text
baseline_delivery/
├─ README.md
├─ BASELINE_SUMMARY_CN.md
├─ data/
│  ├─ key_results.csv
│  ├─ full_summary.csv
│  ├─ full_summary.json
│  └─ full_results.csv
├─ images/
│  ├─ berlin52_best_convergence.png
│  ├─ berlin52_best_route.png
│  ├─ eil51_best_convergence.png
│  ├─ eil51_best_route.png
│  ├─ st70_best_convergence.png
│  ├─ st70_best_route.png
│  ├─ kroA100_best_convergence.png
│  ├─ kroA100_best_route.png
│  ├─ pr124_best_convergence.png
│  └─ pr124_best_route.png
└─ references/
   └─ original_baseline_report.md
```

## Baseline 核心结论

- 小规模和中等规模实例上，`GA + SA` 是最强 baseline。
- 大规模实例 `kroA100`、`pr124` 上，纯 `SA` 的质量和稳定性更好。
- `2-opt` 和 `NearestNeighbor` 适合作为快速对照组。
- 纯 `GA` 不是当前参数下的最佳选择，尤其在大规模数据集上表现偏弱。
- `GA + SA + 2-opt` 没有稳定明显优于 `GA + SA`，说明最后一段 `2-opt` 的边际收益有限。

更详细的中文结论见:

- `BASELINE_SUMMARY_CN.md`

## 本次实验设置

- 数据集: `berlin52`、`eil51`、`st70`、`kroA100`、`pr124`
- 随机种子: `0, 1, 2`
- 实验方法数量: `8`
- 总运行数: `120`
- 数据集加载模式: `strict=True`

8 个实验方法如下:

1. `RandomSearch`
2. `NearestNeighbor`
3. `TwoOpt`
4. `SimulatedAnnealing`
5. `GA`
6. `Ablation_GA_SA`
7. `Ablation_GA_2opt`
8. `Hybrid_GA_SA_2opt`

## 关键接口

项目已经把后续并行化替换所需的接口标准化，核心接口如下:

```python
run_ga(config, dist_matrix, generations)
run_sa(route, dist_matrix, config)
run_2opt(route, dist_matrix)
run_hybrid(config, dist_matrix, sa_config, generations)
benchmark(config_list, dataset_list, seed_list, output_dir, strict_datasets, run_name)
```

这些接口的意义分别是:

- `run_ga`: 运行遗传算法
- `run_sa`: 对已有路径做模拟退火优化
- `run_2opt`: 对已有路径做 2-opt 局部搜索
- `run_hybrid`: 串联 `GA -> SA -> 2-opt`
- `benchmark`: 批量调度数据集、seed 和实验配置，并输出统一结果

## 项目架构

### 1. 代码角色

- `tsp_ga_core.py`
  - 算法核心库
  - 包含数据加载、距离矩阵、GA、SA、2-opt、随机搜索等实现
- `tsp_benchmark_framework.py`
  - 正式实验框架
  - 负责批量实验、记录结果、绘图、生成摘要
- `run_baseline_report.py`
  - 当前推荐的一键 baseline 入口
  - 固定实验列表、数据集列表、seed，并在结束后输出汇总报告
- `ga_tsp_serial.py`
  - 最小 smoke/demo 入口
- `ga_tsp_gif.py`
  - GA -> SA -> 2-opt 可视化入口，用于生成 GIF

### 2. 数据流

```text
TSPLIB 数据集
  -> load_dataset_with_meta()
  -> build_distance_matrix()
  -> run_experiment()
  -> plot_convergence() / plot_route()
  -> results.csv / results.jsonl / summary.json / summary.csv
```

### 3. 后续并行化切入点

建议后续并行优化优先放在 `tsp_ga_core.py` 的三个热点:

1. `GA` 的种群 fitness 评估循环
2. `SA` 的候选解距离评估循环
3. `2-opt` 的邻域搜索循环

这三个部分既是计算瓶颈，也是最适合并行替换而不破坏现有实验框架的位置。

## 如何复现

在项目根目录执行:

```bash
python run_baseline_report.py
```

正式实验输出会自动写入:

```text
outputs/<run_name>_<timestamp>/
```

默认会生成:

- `metadata/run_manifest.json`
- `records/results.csv`
- `records/results.jsonl`
- `summary/summary.json`
- `summary/summary.csv`
- `summary/baseline_report.md`
- `artifacts/convergence/*.png`
- `artifacts/routes/*.png`

## 建议如何使用本交付目录

- 如果要汇报实验结果:
  - 直接使用 `images/` 下的 10 张代表图
- 如果要继续做并行加速:
  - 以 `data/full_results.csv` 和 `data/full_summary.csv` 作为对照基线
- 如果要复核原始输出:
  - 查看 `references/original_baseline_report.md`

## 备注

- 当前用于交付和分析的完整结果目录是:
  - `outputs/baseline_full_20260326_195429`
