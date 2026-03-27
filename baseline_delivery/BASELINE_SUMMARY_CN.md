# 串行 Baseline 中文总结

## 1. 实验范围

- 数据集: `berlin52`、`eil51`、`st70`、`kroA100`、`pr124`
- 随机种子: `0, 1, 2`
- 实验方法: `RandomSearch`、`NearestNeighbor`、`TwoOpt`、`SimulatedAnnealing`、`GA`、`Ablation_GA_SA`、`Ablation_GA_2opt`、`Hybrid_GA_SA_2opt`
- 总运行数: `5 x 3 x 8 = 120`
- 全量结果来源: `outputs/baseline_full_20260326_195429`

## 2. 关键结论

1. 小规模到中等规模数据集上，`GA + SA` 是当前最强的串行 baseline。
2. 大规模数据集上，纯 `SA` 比带 `GA` 前处理的混合方法更稳，也更省时。
3. `2-opt` 和 `NearestNeighbor` 适合作为快速对照组，速度很快，但解质量明显弱于 `SA` / `GA+SA`。
4. 纯 `GA` 在全部 5 个数据集上都不是最优方案，而且在 `kroA100`、`pr124` 上质量和波动都比较差。
5. `Hybrid_GA_SA_2opt` 与 `Ablation_GA_SA` 在这批实验中几乎没有拉开差距，说明最后一段 `2-opt` 在当前实现和参数下增益有限。

## 3. 每个数据集的最佳 baseline

| 数据集 | 最佳单次结果 | 算法 | seed | 最优距离 | 单次耗时(s) | 最佳均值算法 | 均值距离 | 均值耗时(s) |
|---|---|---|---:|---:|---:|---|---:|---:|
| berlin52 | Ablation_GA_SA | GA+SA | 0 | 7544.37 | 14.01 | Ablation_GA_SA | 7544.37 | 15.02 |
| eil51 | Ablation_GA_SA | GA+SA | 2 | 430.24 | 15.59 | Ablation_GA_SA | 436.63 | 15.02 |
| st70 | Ablation_GA_SA | GA+SA | 2 | 684.45 | 22.31 | Ablation_GA_SA | 687.50 | 21.64 |
| kroA100 | SimulatedAnnealing | SA | 2 | 21471.06 | 19.53 | SimulatedAnnealing | 21716.25 | 20.09 |
| pr124 | SimulatedAnnealing | SA | 2 | 59520.56 | 21.44 | SimulatedAnnealing | 60048.17 | 23.64 |

## 4. 建议对外汇报时强调的信息

- 如果目标是做后续并行优化前的可靠基线，推荐把 `SA` 和 `GA+SA` 作为两条主 baseline。
- 如果队友后续只做并行加速而不改算法逻辑，那么最应该优先优化的热点在:
  - `GA` 的种群 fitness 评估
  - `SA` 的候选解评分
  - `2-opt` 的邻域搜索
- 如果后续只保留一个最稳妥的大规模 baseline，建议首选 `SA`。

## 5. 图像说明

`images/` 目录中已提取每个数据集的两张代表图:

- `*_best_convergence.png`: 最佳实验对应的收敛曲线
- `*_best_route.png`: 最佳实验对应的最优路线图

这些图直接可用于组会、报告或交接材料。
