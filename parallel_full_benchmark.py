"""
全量并行算法测试框架
涵盖：纯GA基线、Master-Slave、岛模型(2/4/8岛)、异步岛模型(2/4/8岛)
       GA+SA基线、异步岛模型(4/8岛)、两种退火策略
"""

from __future__ import annotations

import sys
sys.path.append('f:\\课程\\并行算法\\ga_tsp')
sys.path.append('f:\\课程\\并行算法\\ga_tsp\\parallel_outputs\\code')

import time
import json
import csv
import statistics
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Callable, Any
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tsp_ga_core import (
    load_dataset, build_distance_matrix, set_seed, GAConfig, SAConfig
)
from tsp_baselines import PureGABaseline, GASAHybridBaseline

# 导入并行GA模型
from parallel_ga_master_slave import MasterSlaveParallelGA, ParallelGAConfig
from parallel_ga_island import IslandModelParallelGA, IslandModelConfig, IslandConfig
from parallel_ga_async_island import AsyncIslandModelParallelGA, AsyncIslandModelConfig, AsyncIslandConfig

# 导入GA+SA并行模型
from parallel_ga_sa_async4_intra import AsyncIslandGASA, GASAAsync4IntraConfig
from parallel_ga_sa_async4_tempering import AsyncIslandGASATempering, GASAAsync4TemperingConfig
from parallel_ga_sa_async8_intra import AsyncIslandGASA8, GASAAsync8IntraConfig
from parallel_ga_sa_async8_tempering import AsyncIslandGASATempering8, GASAAsync8TemperingConfig


@dataclass
class ModelSpec:
    """模型规格"""
    name: str
    category: str  # 'ga' or 'ga_sa'
    model_type: str  # 模型类型标识
    runner: Callable  # 运行函数
    config: Any  # 模型配置


@dataclass
class TestResult:
    """单次测试结果"""
    model_name: str
    dataset: str
    seed: int
    best_distance: float
    time_total: float
    history: List[float]
    best_route: List[int] = None  # 最佳路线


class ParallelBenchmark:
    """全量并行算法测试框架"""
    
    def __init__(self, output_dir: str = "outputs_parallel"):
        self.output_dir = Path(output_dir)
        self.delivery_dir = Path("parallel_delivery")
        self.results: List[TestResult] = []
        self.datasets_info: Dict[str, dict] = {}
        
        # 创建输出目录
        self._setup_directories()
        
    def _setup_directories(self):
        """设置输出目录结构"""
        # outputs_parallel 结构
        self.dirs = {
            'root': self.output_dir,
            'records': self.output_dir / 'records',
            'summary': self.output_dir / 'summary',
            'metadata': self.output_dir / 'metadata',
            'plots_convergence': self.output_dir / 'artifacts' / 'convergence',
            'plots_route': self.output_dir / 'artifacts' / 'routes',
            'plots_parallel': self.output_dir / 'artifacts' / 'parallel_metrics',
        }
        
        # parallel_delivery 结构
        self.delivery_dirs = {
            'root': self.delivery_dir,
            'reports': self.delivery_dir / 'reports',
            'figures': self.delivery_dir / 'figures',
            'parallel_analysis': self.delivery_dir / 'parallel_analysis',
            'raw_data': self.delivery_dir / 'raw_data',
        }
        
        for d in list(self.dirs.values()) + list(self.delivery_dirs.values()):
            d.mkdir(parents=True, exist_ok=True)
    
    def get_ga_models(self) -> List[ModelSpec]:
        """获取所有GA模型配置"""
        models = []
        
        # 1. 纯GA基线
        models.append(ModelSpec(
            name="GA_Baseline",
            category="ga",
            model_type="baseline",
            runner=self._run_ga_baseline,
            config=GAConfig(name="GA_Baseline", pop_size=100, mutation_rate=0.05, elite_ratio=0.1)
        ))
        
        # 2. Master-Slave模型
        models.append(ModelSpec(
            name="GA_MasterSlave",
            category="ga",
            model_type="master_slave",
            runner=self._run_master_slave,
            config=ParallelGAConfig(
                ga_config=GAConfig(name="GA_MS", pop_size=100, mutation_rate=0.05, elite_ratio=0.1),
                num_threads=4,
            )
        ))
        
        # 3. 岛模型 - 2岛
        models.append(ModelSpec(
            name="GA_Island_2",
            category="ga",
            model_type="island",
            runner=self._run_island,
            config=IslandModelConfig(
                num_islands=2,
                island_config=IslandConfig(sub_pop_size=50, mutation_rate=0.05, elite_ratio=0.1),
                migration_interval=10,
            )
        ))
        
        # 4. 岛模型 - 4岛
        models.append(ModelSpec(
            name="GA_Island_4",
            category="ga",
            model_type="island",
            runner=self._run_island,
            config=IslandModelConfig(
                num_islands=4,
                island_config=IslandConfig(sub_pop_size=25, mutation_rate=0.05, elite_ratio=0.1),
                migration_interval=10,
            )
        ))
        
        # 5. 岛模型 - 8岛
        models.append(ModelSpec(
            name="GA_Island_8",
            category="ga",
            model_type="island",
            runner=self._run_island,
            config=IslandModelConfig(
                num_islands=8,
                island_config=IslandConfig(sub_pop_size=12, mutation_rate=0.05, elite_ratio=0.1),
                migration_interval=10,
            )
        ))
        
        # 6. 异步岛模型 - 2岛
        models.append(ModelSpec(
            name="GA_AsyncIsland_2",
            category="ga",
            model_type="async_island",
            runner=self._run_async_island,
            config=AsyncIslandModelConfig(
                num_islands=2,
                island_config=AsyncIslandConfig(sub_pop_size=50, mutation_rate=0.05, elite_ratio=0.1),
                async_interval=5,
            )
        ))
        
        # 7. 异步岛模型 - 4岛
        models.append(ModelSpec(
            name="GA_AsyncIsland_4",
            category="ga",
            model_type="async_island",
            runner=self._run_async_island,
            config=AsyncIslandModelConfig(
                num_islands=4,
                island_config=AsyncIslandConfig(sub_pop_size=25, mutation_rate=0.05, elite_ratio=0.1),
                async_interval=5,
            )
        ))
        
        # 8. 异步岛模型 - 8岛
        models.append(ModelSpec(
            name="GA_AsyncIsland_8",
            category="ga",
            model_type="async_island",
            runner=self._run_async_island,
            config=AsyncIslandModelConfig(
                num_islands=8,
                island_config=AsyncIslandConfig(sub_pop_size=12, mutation_rate=0.05, elite_ratio=0.1),
                async_interval=5,
            )
        ))
        
        return models
    
    def get_gasa_models(self) -> List[ModelSpec]:
        """获取所有GA+SA模型配置"""
        models = []
        
        # 1. GA+SA基线
        models.append(ModelSpec(
            name="GASA_Baseline",
            category="ga_sa",
            model_type="baseline",
            runner=self._run_gasa_baseline,
            config={
                'ga_config': GAConfig(name="GASA_Base", pop_size=100, mutation_rate=0.05, elite_ratio=0.1),
                'sa_config': SAConfig(initial_temp=1000.0, cooling_rate=0.995, min_temp=0.01, iters_per_temp=200),
            }
        ))
        
        # 2. 异步4岛 + 岛内SA
        models.append(ModelSpec(
            name="GASA_Async4_Intra",
            category="ga_sa",
            model_type="async_intra",
            runner=self._run_gasa_async4_intra,
            config=GASAAsync4IntraConfig(
                num_islands=4,
                sub_pop_size=25,
                sa_initial_temp=1000.0,
                sa_cooling_rate=0.995,
                sa_min_temp=0.01,
                sa_iters_per_temp=200,
            )
        ))
        
        # 3. 异步4岛 + 并行退火
        models.append(ModelSpec(
            name="GASA_Async4_Tempering",
            category="ga_sa",
            model_type="async_tempering",
            runner=self._run_gasa_async4_tempering,
            config=GASAAsync4TemperingConfig(
                num_islands=4,
                sub_pop_size=25,
                base_temp=1000.0,
                cooling_rate=0.995,
                min_temp=0.01,
                iters_per_temp=200,
            )
        ))
        
        # 4. 异步8岛 + 岛内SA
        models.append(ModelSpec(
            name="GASA_Async8_Intra",
            category="ga_sa",
            model_type="async_intra",
            runner=self._run_gasa_async8_intra,
            config=GASAAsync8IntraConfig(
                num_islands=8,
                sub_pop_size=12,
                sa_initial_temp=1000.0,
                sa_cooling_rate=0.995,
                sa_min_temp=0.01,
                sa_iters_per_temp=200,
            )
        ))
        
        # 5. 异步8岛 + 并行退火
        models.append(ModelSpec(
            name="GASA_Async8_Tempering",
            category="ga_sa",
            model_type="async_tempering",
            runner=self._run_gasa_async8_tempering,
            config=GASAAsync8TemperingConfig(
                num_islands=8,
                sub_pop_size=12,
                base_temp=1000.0,
                cooling_rate=0.995,
                min_temp=0.01,
                iters_per_temp=200,
            )
        ))
        
        return models
    
    # Runner functions
    def _run_ga_baseline(self, dist_matrix: np.ndarray, config: GAConfig, generations: int) -> dict:
        ga = PureGABaseline(config, generations=generations)
        result = ga.run(dist_matrix)
        return {
            'best_distance': result.best_distance,
            'history': result.history,
            'best_route': result.best_route,
        }
    
    def _run_master_slave(self, dist_matrix: np.ndarray, config: ParallelGAConfig, generations: int) -> dict:
        ga = MasterSlaveParallelGA(config)
        result = ga.run(dist_matrix, generations=generations)
        return {
            'best_distance': result.best_distance,
            'history': result.history,
            'best_route': result.best_route,
        }
    
    def _run_island(self, dist_matrix: np.ndarray, config: IslandModelConfig, generations: int) -> dict:
        ga = IslandModelParallelGA(config)
        result = ga.run(dist_matrix, generations=generations)
        return {
            'best_distance': result.best_distance,
            'history': result.history,
            'best_route': result.best_route,
        }
    
    def _run_async_island(self, dist_matrix: np.ndarray, config: AsyncIslandModelConfig, generations: int) -> dict:
        ga = AsyncIslandModelParallelGA(config)
        result = ga.run(dist_matrix, generations=generations)
        return {
            'best_distance': result.best_distance,
            'history': result.history,
            'best_route': result.best_route,
        }
    
    def _run_gasa_baseline(self, dist_matrix: np.ndarray, config: dict, generations: int) -> dict:
        ga_sa = GASAHybridBaseline(
            ga_config=config['ga_config'],
            sa_config=config['sa_config'],
            generations=generations,
        )
        result = ga_sa.run(dist_matrix)
        return {
            'best_distance': result.best_distance,
            'history': result.history,
            'best_route': result.best_route,
        }
    
    def _run_gasa_async4_intra(self, dist_matrix: np.ndarray, config: GASAAsync4IntraConfig, generations: int) -> dict:
        ga = AsyncIslandGASA(config)
        result = ga.run(dist_matrix, generations=generations)
        return result
    
    def _run_gasa_async4_tempering(self, dist_matrix: np.ndarray, config: GASAAsync4TemperingConfig, generations: int) -> dict:
        ga = AsyncIslandGASATempering(config)
        result = ga.run(dist_matrix, generations=generations)
        return result
    
    def _run_gasa_async8_intra(self, dist_matrix: np.ndarray, config: GASAAsync8IntraConfig, generations: int) -> dict:
        ga = AsyncIslandGASA8(config)
        result = ga.run(dist_matrix, generations=generations)
        return result
    
    def _run_gasa_async8_tempering(self, dist_matrix: np.ndarray, config: GASAAsync8TemperingConfig, generations: int) -> dict:
        ga = AsyncIslandGASATempering8(config)
        result = ga.run(dist_matrix, generations=generations)
        return result
    
    def run_single_test(self, model: ModelSpec, dataset: str, seed: int, 
                       generations: int = 200) -> TestResult:
        """运行单次测试"""
        cities = load_dataset(dataset, strict=False)
        dist_matrix = build_distance_matrix(cities)
        
        set_seed(seed)
        start = time.perf_counter()
        result = model.runner(dist_matrix, model.config, generations)
        elapsed = time.perf_counter() - start
        
        return TestResult(
            model_name=model.name,
            dataset=dataset,
            seed=seed,
            best_distance=result['best_distance'],
            time_total=elapsed,
            history=result['history'],
            best_route=result.get('best_route', None),
        )
    
    def run_full_benchmark(self, datasets: List[str], seeds: List[int], 
                          generations: int = 200):
        """运行全量测试"""
        all_models = self.get_ga_models() + self.get_gasa_models()
        
        total_runs = len(all_models) * len(datasets) * len(seeds)
        current = 0
        
        print(f"开始全量测试: {len(all_models)}个模型 × {len(datasets)}个数据集 × {len(seeds)}次运行 = {total_runs}次")
        print("=" * 80)
        
        for model in all_models:
            print(f"\n测试模型: {model.name}")
            for dataset in datasets:
                # 加载城市坐标用于路线可视化
                cities = load_dataset(dataset, strict=False)
                
                for seed in seeds:
                    current += 1
                    print(f"  [{current}/{total_runs}] {model.name} | {dataset} | seed={seed}", end=" ")
                    
                    try:
                        result = self.run_single_test(model, dataset, seed, generations)
                        self.results.append(result)
                        print(f"-> dist={result.best_distance:.2f}, time={result.time_total:.3f}s")
                        
                        # 保存最佳路线可视化图
                        if result.best_route is not None:
                            self._plot_route(
                                cities, result.best_route,
                                self.dirs['plots_route'] / f"{model.name}_{dataset}_seed{seed}_route.png",
                                title=f"{model.name} | {dataset} | seed={seed} | dist={result.best_distance:.2f}"
                            )
                    except Exception as e:
                        print(f"-> ERROR: {e}")
        
        print("\n" + "=" * 80)
        print("测试完成！")
        
        # 保存结果
        self._save_results()
        self._generate_visualizations()
        self._generate_report()
        
    def _plot_route(self, cities: np.ndarray, route: List[int], out_path: Path, title: str) -> None:
        """绘制路线可视化图（与tsp_benchmark_framework.py风格一致）"""
        if not route:
            return
        coords = np.array([cities[i] for i in route] + [cities[route[0]]])
        plt.style.use("bmh")
        plt.figure(figsize=(8, 5))
        plt.plot(coords[:, 0], coords[:, 1], "-o", markersize=3, linewidth=1.2, color="#d62728")
        plt.scatter(coords[0, 0], coords[0, 1], marker="*", s=160, color="gold", edgecolors="black", linewidths=0.6)
        plt.title(title)
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close()
    
    def _save_results(self):
        """保存测试结果"""
        # CSV格式
        csv_path = self.dirs['records'] / 'results.csv'
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['model_name', 'dataset', 'seed', 'best_distance', 'time_total', 'history_len'])
            for r in self.results:
                writer.writerow([r.model_name, r.dataset, r.seed, r.best_distance, r.time_total, len(r.history)])
        
        # JSON格式
        json_path = self.dirs['records'] / 'results.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump([{
                'model_name': r.model_name,
                'dataset': r.dataset,
                'seed': r.seed,
                'best_distance': r.best_distance,
                'time_total': r.time_total,
                'history': r.history,
            } for r in self.results], f, indent=2)
        
        print(f"\n结果已保存: {csv_path}")
    
    def _generate_visualizations(self):
        """生成可视化图表"""
        print("\n生成可视化图表...")
        
        # 基础图表
        self._plot_convergence_curves()
        self._plot_performance_comparison()
        
        # 并行专用指标
        self._plot_speedup_analysis()
        self._plot_parallel_efficiency()
        self._plot_scalability_analysis()
        
        print("图表生成完成！")
    
    def _plot_convergence_curves(self):
        """绘制收敛曲线"""
        datasets = list(set(r.dataset for r in self.results))
        
        for dataset in datasets:
            plt.figure(figsize=(12, 6))
            plt.style.use('bmh')
            
            dataset_results = [r for r in self.results if r.dataset == dataset]
            models = list(set(r.model_name for r in dataset_results))
            
            for model in models:
                model_results = [r for r in dataset_results if r.model_name == model]
                # 取平均历史
                max_len = max(len(r.history) for r in model_results)
                histories = []
                for r in model_results:
                    hist = r.history + [r.history[-1]] * (max_len - len(r.history))
                    histories.append(hist)
                avg_history = [statistics.mean(h[i] for h in histories) for i in range(max_len)]
                
                plt.plot(avg_history, label=model, linewidth=1.5, alpha=0.8)
            
            plt.title(f'Convergence Curves - {dataset}', fontsize=14, fontweight='bold')
            plt.xlabel('Generation', fontsize=12)
            plt.ylabel('Best Distance', fontsize=12)
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.tight_layout()
            
            save_path = self.dirs['plots_convergence'] / f'convergence_{dataset}.png'
            plt.savefig(save_path, dpi=180, bbox_inches='tight')
            plt.close()
            
            # 复制到delivery目录
            delivery_path = self.delivery_dirs['figures'] / f'convergence_{dataset}.png'
            plt.figure(figsize=(12, 6))
            plt.style.use('bmh')
            for model in models:
                model_results = [r for r in dataset_results if r.model_name == model]
                max_len = max(len(r.history) for r in model_results)
                histories = []
                for r in model_results:
                    hist = r.history + [r.history[-1]] * (max_len - len(r.history))
                    histories.append(hist)
                avg_history = [statistics.mean(h[i] for h in histories) for i in range(max_len)]
                plt.plot(avg_history, label=model, linewidth=1.5, alpha=0.8)
            plt.title(f'Convergence Curves - {dataset}', fontsize=14, fontweight='bold')
            plt.xlabel('Generation', fontsize=12)
            plt.ylabel('Best Distance', fontsize=12)
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.tight_layout()
            plt.savefig(delivery_path, dpi=180, bbox_inches='tight')
            plt.close()
    
    def _plot_performance_comparison(self):
        """绘制性能对比图"""
        datasets = list(set(r.dataset for r in self.results))
        
        for dataset in datasets:
            dataset_results = [r for r in self.results if r.dataset == dataset]
            models = sorted(list(set(r.model_name for r in dataset_results)))
            
            # 计算统计数据
            means = []
            stds = []
            for model in models:
                model_results = [r.best_distance for r in dataset_results if r.model_name == model]
                means.append(statistics.mean(model_results))
                stds.append(statistics.stdev(model_results) if len(model_results) > 1 else 0)
            
            # 绘制
            plt.figure(figsize=(14, 6))
            plt.style.use('bmh')
            x = range(len(models))
            plt.bar(x, means, yerr=stds, capsize=5, alpha=0.7, color='steelblue', edgecolor='black')
            plt.xticks(x, models, rotation=45, ha='right', fontsize=9)
            plt.title(f'Performance Comparison - {dataset}', fontsize=14, fontweight='bold')
            plt.ylabel('Best Distance (mean ± std)', fontsize=12)
            plt.grid(True, linestyle='--', alpha=0.3, axis='y')
            plt.tight_layout()
            
            save_path = self.dirs['plots_convergence'] / f'performance_{dataset}.png'
            plt.savefig(save_path, dpi=180, bbox_inches='tight')
            plt.close()
    
    def _plot_speedup_analysis(self):
        """绘制加速比分析图"""
        datasets = list(set(r.dataset for r in self.results))
        
        for dataset in datasets:
            dataset_results = [r for r in self.results if r.dataset == dataset]
            
            # 获取基线时间
            ga_baseline_time = None
            gasa_baseline_time = None
            
            ga_baseline_results = [r for r in dataset_results if r.model_name == 'GA_Baseline']
            if ga_baseline_results:
                ga_baseline_time = statistics.mean(r.time_total for r in ga_baseline_results)
            
            gasa_baseline_results = [r for r in dataset_results if r.model_name == 'GASA_Baseline']
            if gasa_baseline_results:
                gasa_baseline_time = statistics.mean(r.time_total for r in gasa_baseline_results)
            
            # 计算各模型加速比
            speedups = {}
            for model_name in set(r.model_name for r in dataset_results):
                if model_name in ['GA_Baseline', 'GASA_Baseline']:
                    continue
                
                model_results = [r for r in dataset_results if r.model_name == model_name]
                avg_time = statistics.mean(r.time_total for r in model_results)
                
                if model_name.startswith('GA_') and ga_baseline_time:
                    speedups[model_name] = ga_baseline_time / avg_time
                elif model_name.startswith('GASA_') and gasa_baseline_time:
                    speedups[model_name] = gasa_baseline_time / avg_time
            
            if speedups:
                plt.figure(figsize=(12, 6))
                plt.style.use('bmh')
                
                models = list(speedups.keys())
                values = list(speedups.values())
                colors = ['green' if v > 1 else 'red' for v in values]
                
                plt.barh(models, values, color=colors, alpha=0.7, edgecolor='black')
                plt.axvline(x=1, color='black', linestyle='--', linewidth=2, label='Baseline (1x)')
                plt.xlabel('Speedup Ratio', fontsize=12)
                plt.title(f'Speedup Analysis - {dataset}', fontsize=14, fontweight='bold')
                plt.legend(fontsize=10)
                plt.grid(True, linestyle='--', alpha=0.3, axis='x')
                plt.tight_layout()
                
                save_path = self.dirs['plots_parallel'] / f'speedup_{dataset}.png'
                plt.savefig(save_path, dpi=180, bbox_inches='tight')
                
                # 保存到delivery
                delivery_path = self.delivery_dirs['parallel_analysis'] / f'speedup_{dataset}.png'
                plt.savefig(delivery_path, dpi=180, bbox_inches='tight')
                plt.close()
    
    def _plot_parallel_efficiency(self):
        """绘制并行效率图"""
        # 按岛数量分组分析
        island_counts = [2, 4, 8]
        
        for dataset in set(r.dataset for r in self.results):
            dataset_results = [r for r in self.results if r.dataset == dataset]
            
            plt.figure(figsize=(12, 6))
            plt.style.use('bmh')
            
            # GA模型效率
            ga_baseline_time = None
            ga_baseline_results = [r for r in dataset_results if r.model_name == 'GA_Baseline']
            if ga_baseline_results:
                ga_baseline_time = statistics.mean(r.time_total for r in ga_baseline_results)
            
            if ga_baseline_time:
                for model_type, marker, color in [
                    ('Island', 'o', 'blue'),
                    ('AsyncIsland', 's', 'green'),
                ]:
                    efficiencies = []
                    valid_counts = []
                    
                    for n in island_counts:
                        model_name = f'GA_{model_type}_{n}'
                        model_results = [r for r in dataset_results if r.model_name == model_name]
                        if model_results:
                            avg_time = statistics.mean(r.time_total for r in model_results)
                            speedup = ga_baseline_time / avg_time
                            efficiency = speedup / n * 100  # 百分比
                            efficiencies.append(efficiency)
                            valid_counts.append(n)
                    
                    if efficiencies:
                        plt.plot(valid_counts, efficiencies, marker=marker, linewidth=2, 
                                markersize=8, label=f'GA {model_type}', color=color)
            
            plt.xlabel('Number of Islands', fontsize=12)
            plt.ylabel('Parallel Efficiency (%)', fontsize=12)
            plt.title(f'Parallel Efficiency - {dataset}', fontsize=14, fontweight='bold')
            plt.legend(fontsize=10)
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.xticks(island_counts)
            plt.tight_layout()
            
            save_path = self.dirs['plots_parallel'] / f'efficiency_{dataset}.png'
            plt.savefig(save_path, dpi=180, bbox_inches='tight')
            
            delivery_path = self.delivery_dirs['parallel_analysis'] / f'efficiency_{dataset}.png'
            plt.savefig(delivery_path, dpi=180, bbox_inches='tight')
            plt.close()
    
    def _plot_scalability_analysis(self):
        """绘制可扩展性分析图"""
        datasets = list(set(r.dataset for r in self.results))
        
        # 按数据集大小排序
        dataset_sizes = {}
        for dataset in datasets:
            try:
                cities = load_dataset(dataset, strict=False)
                dataset_sizes[dataset] = len(cities)
            except:
                dataset_sizes[dataset] = 0
        
        sorted_datasets = sorted(datasets, key=lambda d: dataset_sizes.get(d, 0))
        
        # 分析不同规模下的加速比
        plt.figure(figsize=(14, 8))
        plt.style.use('bmh')
        
        models_to_plot = ['GA_AsyncIsland_4', 'GA_AsyncIsland_8', 'GASA_Async4_Intra', 'GASA_Async8_Intra']
        colors = plt.cm.tab10(np.linspace(0, 1, len(models_to_plot)))
        
        for idx, model_name in enumerate(models_to_plot):
            speedups = []
            sizes = []
            
            for dataset in sorted_datasets:
                dataset_results = [r for r in self.results if r.dataset == dataset]
                
                # 获取基线
                if model_name.startswith('GA_'):
                    baseline_results = [r for r in dataset_results if r.model_name == 'GA_Baseline']
                else:
                    baseline_results = [r for r in dataset_results if r.model_name == 'GASA_Baseline']
                
                model_results = [r for r in dataset_results if r.model_name == model_name]
                
                if baseline_results and model_results:
                    baseline_time = statistics.mean(r.time_total for r in baseline_results)
                    model_time = statistics.mean(r.time_total for r in model_results)
                    speedups.append(baseline_time / model_time)
                    sizes.append(dataset_sizes.get(dataset, 0))
            
            if speedups:
                plt.plot(sizes, speedups, marker='o', linewidth=2, markersize=8,
                        label=model_name, color=colors[idx])
        
        plt.axhline(y=1, color='black', linestyle='--', linewidth=2, label='Baseline')
        plt.xlabel('Problem Size (Number of Cities)', fontsize=12)
        plt.ylabel('Speedup Ratio', fontsize=12)
        plt.title('Scalability Analysis - Speedup vs Problem Size', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10, bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        save_path = self.dirs['plots_parallel'] / 'scalability_analysis.png'
        plt.savefig(save_path, dpi=180, bbox_inches='tight')
        
        delivery_path = self.delivery_dirs['parallel_analysis'] / 'scalability_analysis.png'
        plt.savefig(delivery_path, dpi=180, bbox_inches='tight')
        plt.close()
    
    def _generate_report(self):
        """生成测试报告"""
        report_lines = []
        report_lines.append("# 并行算法全量测试报告")
        report_lines.append("")
        report_lines.append(f"**测试时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"**测试配置**: 5次独立运行，200代")
        report_lines.append("")
        
        # 汇总统计
        report_lines.append("## 测试结果汇总")
        report_lines.append("")
        report_lines.append("| 模型 | 数据集 | 平均最优距离 | 平均时间(s) | 加速比 |")
        report_lines.append("|------|--------|-------------|------------|--------|")
        
        datasets = sorted(list(set(r.dataset for r in self.results)))
        models = sorted(list(set(r.model_name for r in self.results)))
        
        for dataset in datasets:
            dataset_results = [r for r in self.results if r.dataset == dataset]
            
            # 获取基线时间
            ga_baseline_time = None
            gasa_baseline_time = None
            
            ga_baseline_results = [r for r in dataset_results if r.model_name == 'GA_Baseline']
            if ga_baseline_results:
                ga_baseline_time = statistics.mean(r.time_total for r in ga_baseline_results)
            
            gasa_baseline_results = [r for r in dataset_results if r.model_name == 'GASA_Baseline']
            if gasa_baseline_results:
                gasa_baseline_time = statistics.mean(r.time_total for r in gasa_baseline_results)
            
            for model in models:
                model_results = [r for r in dataset_results if r.model_name == model]
                if not model_results:
                    continue
                
                avg_dist = statistics.mean(r.best_distance for r in model_results)
                avg_time = statistics.mean(r.time_total for r in model_results)
                
                # 计算加速比
                speedup = "-"
                if model.startswith('GA_') and ga_baseline_time and model != 'GA_Baseline':
                    speedup = f"{ga_baseline_time / avg_time:.2f}x"
                elif model.startswith('GASA_') and gasa_baseline_time and model != 'GASA_Baseline':
                    speedup = f"{gasa_baseline_time / avg_time:.2f}x"
                elif model in ['GA_Baseline', 'GASA_Baseline']:
                    speedup = "1.00x"
                
                report_lines.append(f"| {model} | {dataset} | {avg_dist:.2f} | {avg_time:.3f} | {speedup} |")
        
        report_lines.append("")
        report_lines.append("## 关键发现")
        report_lines.append("")
        report_lines.append("1. **加速比分析**: 并行模型相比基线模型的性能提升")
        report_lines.append("2. **解质量分析**: 各模型找到的最优解质量对比")
        report_lines.append("3. **可扩展性**: 随着问题规模增大，并行效率的变化")
        report_lines.append("")
        
        # 保存报告
        report_path = self.delivery_dirs['reports'] / 'parallel_benchmark_report.md'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
        
        print(f"\n报告已生成: {report_path}")


def main():
    parser = argparse.ArgumentParser(description='全量并行算法测试框架')
    parser.add_argument('--datasets', nargs='+', 
                       default=['berlin52', 'eil51', 'st70', 'kroA100', 'pr124'],
                       help='测试数据集列表')
    parser.add_argument('--seeds', nargs='+', type=int, 
                       default=[0, 1, 2, 3, 4],
                       help='随机种子列表')
    parser.add_argument('--generations', type=int, default=200,
                       help='每代运行次数')
    parser.add_argument('--output-dir', default='outputs_parallel',
                       help='输出目录')
    
    args = parser.parse_args()
    
    benchmark = ParallelBenchmark(output_dir=args.output_dir)
    benchmark.run_full_benchmark(
        datasets=args.datasets,
        seeds=args.seeds,
        generations=args.generations,
    )


if __name__ == '__main__':
    main()
