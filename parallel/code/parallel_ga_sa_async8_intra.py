"""
GA+SA Hybrid with Async Island Model (8 Islands) + Intra-Island SA Parallelization

方案3: 异步8岛GA + 岛内SA并行化
- GA部分: 异步8岛模型
- SA部分: 最后对全局最优执行SA精修（与基线公平对比）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional
import time
import random

import numpy as np
from numba import njit, prange

import sys
sys.path.append('f:\\课程\\并行算法\\ga_tsp')

from tsp_ga_core import (
    GAResult,
    SAConfig,
    init_population,
    select_parent,
    crossover,
    mutate,
    route_distance,
    set_seed,
    load_dataset,
    build_distance_matrix,
    run_sa,
)


@dataclass
class GASAAsync8IntraConfig:
    """GA+SA异步8岛+岛内SA并行化配置"""
    # GA配置
    num_islands: int = 8
    sub_pop_size: int = 12  # 100/8 ≈ 12
    mutation_rate: float = 0.05
    elite_ratio: float = 0.1
    migration_interval: int = 10
    migration_size: int = 1
    
    # SA配置（使用基线配置）
    sa_initial_temp: float = 1000.0
    sa_cooling_rate: float = 0.995
    sa_min_temp: float = 0.01
    sa_iters_per_temp: int = 200
    
    # 混合策略
    sa_interval: int = 999999  # 只在最后执行


@njit(parallel=True, cache=True, fastmath=True)
def parallel_evaluate_fitness(population: np.ndarray, dist_matrix: np.ndarray) -> np.ndarray:
    """并行评估种群适应度"""
    pop_size = population.shape[0]
    city_count = population.shape[1]
    fitnesses = np.empty(pop_size, dtype=np.float64)
    
    for i in prange(pop_size):
        route = population[i]
        dist = 0.0
        for j in range(city_count - 1):
            dist += dist_matrix[route[j], route[j + 1]]
        dist += dist_matrix[route[city_count - 1], route[0]]
        fitnesses[i] = 1.0 / (dist + 1e-10)
    
    return fitnesses


class AsyncIslandGASA8:
    """异步岛模型GA+SA混合算法（8岛）"""
    
    def __init__(self, config: GASAAsync8IntraConfig):
        self.config = config
        self.islands: List[dict] = []
        self.global_best_route: Optional[np.ndarray] = None
        self.global_best_distance = float('inf')
        self.history: List[float] = []
    
    def run(
        self,
        dist_matrix: np.ndarray,
        generations: int = 800,
        on_generation: Callable[[int, float], None] | None = None,
    ) -> dict:
        city_count = dist_matrix.shape[0]
        
        # 初始化所有岛
        for i in range(self.config.num_islands):
            pop = init_population(
                pop_size=self.config.sub_pop_size,
                city_count=city_count,
                dist_matrix=dist_matrix,
                strategy="random",
            )
            self.islands.append({
                'id': i,
                'population': pop,
                'generation': 0,
                'best_route': None,
                'best_distance': float('inf'),
            })
        
        # 异步运行
        for gen in range(generations):
            # 随机选择一个岛进行多代进化（模拟异步）
            island_idx = gen % self.config.num_islands
            island = self.islands[island_idx]
            
            # 该岛进化
            self._evolve_island(island, dist_matrix)
            
            # 检查该岛是否需要迁移
            if island['generation'] % self.config.migration_interval == 0:
                self._async_migrate(island_idx, dist_matrix)
            
            # 更新全局最优
            if island['best_distance'] < self.global_best_distance:
                self.global_best_distance = island['best_distance']
                self.global_best_route = island['best_route'].copy()
            
            self.history.append(self.global_best_distance)
            
            if on_generation:
                on_generation(gen, self.global_best_distance)
        
        # 最后对全局最优执行SA精修（与基线公平对比）
        optimized_route, optimized_dist, _ = run_sa(
            self.global_best_route,
            dist_matrix,
            SAConfig(
                initial_temp=self.config.sa_initial_temp,
                cooling_rate=self.config.sa_cooling_rate,
                min_temp=self.config.sa_min_temp,
                iters_per_temp=self.config.sa_iters_per_temp,
            ),
        )
        if optimized_dist < self.global_best_distance:
            self.global_best_distance = optimized_dist
            self.global_best_route = optimized_route.copy()
        
        return {
            'best_route': self.global_best_route,
            'best_distance': self.global_best_distance,
            'history': self.history,
        }
    
    def _evolve_island(self, island: dict, dist_matrix: np.ndarray):
        """进化单个岛一代"""
        population = island['population']
        
        # 评估适应度
        pop_array = np.array(population, dtype=np.int32)
        fitnesses = parallel_evaluate_fitness(pop_array, dist_matrix)
        
        # 更新岛最优
        best_idx = int(np.argmax(fitnesses))
        current_best_dist = 1.0 / fitnesses[best_idx]
        if current_best_dist < island['best_distance']:
            island['best_distance'] = current_best_dist
            island['best_route'] = population[best_idx].copy()
        
        # 遗传操作
        new_population = []
        elite_size = max(1, int(self.config.sub_pop_size * self.config.elite_ratio))
        
        sorted_indices = np.argsort(fitnesses)[::-1]
        for i in range(elite_size):
            new_population.append(population[sorted_indices[i]].copy())
        
        while len(new_population) < self.config.sub_pop_size:
            parent1 = select_parent(population, fitnesses, "roulette", 3)
            parent2 = select_parent(population, fitnesses, "roulette", 3)
            child = crossover(parent1, parent2, "ox")
            child = mutate(child, self.config.mutation_rate, "swap")
            new_population.append(child)
        
        island['population'] = new_population
        island['generation'] += 1
    
    def _async_migrate(self, island_idx: int, dist_matrix: np.ndarray):
        """异步迁移"""
        n = self.config.num_islands
        island = self.islands[island_idx]
        
        # 选择最优个体迁移到随机邻居
        population = island['population']
        pop_array = np.array(population, dtype=np.int32)
        fitnesses = parallel_evaluate_fitness(pop_array, dist_matrix)
        best_idx = int(np.argmax(fitnesses))
        emigrant = population[best_idx].copy()
        
        # 随机选择邻居
        neighbors = [(island_idx - 1) % n, (island_idx + 1) % n]
        target_idx = random.choice(neighbors)
        target_island = self.islands[target_idx]
        
        # 替换目标岛最差个体
        target_pop = target_island['population']
        target_array = np.array(target_pop, dtype=np.int32)
        target_fitnesses = parallel_evaluate_fitness(target_array, dist_matrix)
        worst_idx = int(np.argmin(target_fitnesses))
        target_pop[worst_idx] = emigrant


def main():
    """测试异步8岛GA+SA"""
    print("=" * 80)
    print("GA+SA Async Island (8) + Intra-Island SA Parallelization")
    print("=" * 80)
    
    cities = load_dataset("berlin52", strict=False)
    dist_matrix = build_distance_matrix(cities)
    
    config = GASAAsync8IntraConfig(
        num_islands=8,
        sub_pop_size=12,
    )
    
    set_seed(42)
    ga = AsyncIslandGASA8(config)
    
    start = time.perf_counter()
    result = ga.run(dist_matrix, generations=200)
    elapsed = time.perf_counter() - start
    
    print(f"\nTime: {elapsed:.3f}s")
    print(f"Best distance: {result['best_distance']:.2f}")
    print(f"History length: {len(result['history'])}")


if __name__ == "__main__":
    main()
