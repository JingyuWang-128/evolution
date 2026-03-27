"""
Master-Slave Parallel Genetic Algorithm for TSP

使用Numba的prange实现适应度评估的并行化。
遵循项目要求：优先使用多线程，使用Numba的prange进行并行循环。
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from numba import njit, prange, set_num_threads, get_num_threads

import sys
sys.path.append('f:\\课程\\并行算法\\ga_tsp')

from tsp_ga_core import (
    GAConfig,
    GAResult,
    init_population,
    select_parent,
    crossover,
    mutate,
    route_distance,
    set_seed,
    load_dataset,
    build_distance_matrix,
)


@dataclass
class ParallelGAConfig:
    """并行GA配置"""
    ga_config: GAConfig
    num_threads: int = 4  # 并行线程数


@njit(parallel=True, cache=True, fastmath=True)
def parallel_evaluate_fitness(
    population: np.ndarray,
    dist_matrix: np.ndarray
) -> np.ndarray:
    """
    并行评估种群中所有个体的适应度。
    
    使用Numba的prange将循环分配给多个线程。
    每个线程计算一部分个体的适应度。
    
    Args:
        population: 种群矩阵，shape (pop_size, city_count)
        dist_matrix: 距离矩阵，shape (city_count, city_count)
    
    Returns:
        fitnesses: 适应度数组，shape (pop_size,)
    """
    pop_size = population.shape[0]
    city_count = population.shape[1]
    fitnesses = np.empty(pop_size, dtype=np.float64)
    
    # prange自动将迭代分配给多个线程
    for i in prange(pop_size):
        route = population[i]
        distance = 0.0
        
        # 计算路径总距离
        # 使用局部变量减少内存访问
        dist_mat = dist_matrix
        for j in range(city_count):
            from_city = route[j - 1]  # 循环：route[-1]是最后一个元素
            to_city = route[j]
            distance += dist_mat[from_city, to_city]
        
        # 适应度 = 1/距离
        fitnesses[i] = 1.0 / distance
    
    return fitnesses


@njit(cache=True, fastmath=True)
def evaluate_fitness_single(route: np.ndarray, dist_matrix: np.ndarray) -> float:
    """计算单个路径的适应度"""
    distance = 0.0
    n = len(route)
    for i in range(n):
        distance += dist_matrix[route[i - 1], route[i]]
    return 1.0 / distance


class MasterSlaveParallelGA:
    """
    Master-Slave并行遗传算法。
    
    Master负责控制流程（选择、交叉、变异），
    Slave线程（通过prange）并行计算适应度。
    """
    
    def __init__(self, config: ParallelGAConfig):
        """
        初始化Master-Slave并行GA。
        
        Args:
            config: 并行GA配置
        """
        self.config = config
        self.ga_config = config.ga_config
        
        # 设置Numba线程数
        if config.num_threads > 0:
            set_num_threads(config.num_threads)
        self.num_threads = get_num_threads()
        
    def run(
        self,
        dist_matrix: np.ndarray,
        generations: int = 800,
        on_generation: Callable[[int, List[int], float], None] | None = None,
    ) -> GAResult:
        """
        执行Master-Slave并行GA。
        
        Args:
            dist_matrix: 距离矩阵
            generations: 迭代代数
            on_generation: 每代回调函数
        
        Returns:
            GAResult: 优化结果
        """
        city_count = dist_matrix.shape[0]
        elite_size = max(1, int(self.ga_config.pop_size * self.ga_config.elite_ratio))
        
        # 初始化种群（串行）
        population = init_population(
            pop_size=self.ga_config.pop_size,
            city_count=city_count,
            dist_matrix=dist_matrix,
            strategy=self.ga_config.initializer,
        )
        
        history: List[float] = []
        global_best_dist = float("inf")
        global_best_route: List[int] | None = None
        
        # 主循环
        for gen in range(generations):
            # ========== 并行阶段：适应度评估 ==========
            # 将种群转换为numpy数组以便Numba处理
            pop_array = np.array(population, dtype=np.int32)
            
            # 并行评估适应度
            fitnesses = parallel_evaluate_fitness(pop_array, dist_matrix)
            distances = 1.0 / fitnesses
            
            # ========== 串行阶段：更新最优解 ==========
            current_best_idx = int(np.argmin(distances))
            current_best_dist = float(distances[current_best_idx])
            
            if current_best_dist < global_best_dist:
                global_best_dist = current_best_dist
                global_best_route = population[current_best_idx].copy()
            
            history.append(global_best_dist)
            
            if on_generation is not None and global_best_route is not None:
                on_generation(gen, list(global_best_route), global_best_dist)
            
            # ========== 串行阶段：遗传操作 ==========
            # 精英保留
            elite_indices = np.argsort(fitnesses)[-elite_size:]
            next_population = [population[int(idx)].copy() for idx in elite_indices]
            
            # 生成新一代
            while len(next_population) < self.ga_config.pop_size:
                # 选择父代
                p1 = select_parent(
                    population,
                    fitnesses.tolist(),
                    strategy=self.ga_config.selection,
                    tournament_size=self.ga_config.tournament_size,
                )
                p2 = select_parent(
                    population,
                    fitnesses.tolist(),
                    strategy=self.ga_config.selection,
                    tournament_size=self.ga_config.tournament_size,
                )
                
                # 交叉
                child = crossover(p1, p2, strategy=self.ga_config.crossover)
                
                # 变异
                child = mutate(child, self.ga_config.mutation_rate, strategy=self.ga_config.mutation)
                
                next_population.append(child)
            
            population = next_population
        
        if global_best_route is None:
            raise RuntimeError("GA did not produce a valid route.")
        
        return GAResult(
            history=history,
            best_route=global_best_route,
            best_distance=global_best_dist,
        )


def run_parallel_ga_benchmark(
    dataset_name: str = "berlin52",
    seed: int = 42,
    generations: int = 200,
    pop_size: int = 100,
    num_threads_list: List[int] = [1, 2, 4, 8],
    verbose: bool = True,
) -> Dict[int, Dict]:
    """
    运行并行GA基准测试，比较不同线程数的性能。
    
    Args:
        dataset_name: 数据集名称
        seed: 随机种子
        generations: 迭代代数
        pop_size: 种群大小
        num_threads_list: 测试的线程数列表
        verbose: 是否输出详细信息
    
    Returns:
        各线程数的测试结果
    """
    # 加载数据
    cities = load_dataset(dataset_name, strict=False)
    dist_matrix = build_distance_matrix(cities)
    
    if verbose:
        print(f"Master-Slave Parallel GA Benchmark")
        print(f"Dataset: {dataset_name} ({len(cities)} cities)")
        print(f"Generations: {generations}, Pop size: {pop_size}")
        print("=" * 60)
    
    results = {}
    base_time = None
    
    for num_threads in num_threads_list:
        set_seed(seed)
        
        ga_config = GAConfig(
            name=f"ParallelGA_{num_threads}t",
            pop_size=pop_size,
            mutation_rate=0.05,
            elite_ratio=0.1,
            selection="tournament",
            tournament_size=3,
            crossover="ox",
            mutation="swap",
            initializer="random",
        )
        
        config = ParallelGAConfig(
            ga_config=ga_config,
            num_threads=num_threads,
        )
        
        ga = MasterSlaveParallelGA(config)
        
        start_time = time.perf_counter()
        result = ga.run(dist_matrix, generations=generations)
        elapsed = time.perf_counter() - start_time
        
        results[num_threads] = {
            "best_distance": result.best_distance,
            "time": elapsed,
            "history": result.history,
        }
        
        if base_time is None:
            base_time = elapsed
        
        speedup = base_time / elapsed if elapsed > 0 else 1.0
        efficiency = speedup / num_threads * 100
        
        if verbose:
            print(f"Threads: {num_threads:2d} | "
                  f"Time: {elapsed:6.2f}s | "
                  f"Speedup: {speedup:4.2f}x | "
                  f"Efficiency: {efficiency:5.1f}% | "
                  f"Best: {result.best_distance:.2f}")
    
    if verbose:
        print("=" * 60)
    
    return results


if __name__ == "__main__":
    # 运行基准测试
    print("=" * 70)
    print("Master-Slave Parallel GA for TSP")
    print("=" * 70)
    
    # 测试不同线程数
    results = run_parallel_ga_benchmark(
        dataset_name="berlin52",
        seed=42,
        generations=200,
        pop_size=100,
        num_threads_list=[1, 2, 4],
        verbose=True,
    )
    
    print("\nBenchmark completed!")
    print(f"Optimal thread count: {get_num_threads()}")
