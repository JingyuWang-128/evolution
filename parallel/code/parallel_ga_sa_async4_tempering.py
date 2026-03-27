"""
GA+SA Hybrid with Async Island Model (4 Islands) + Parallel Tempering SA

方案2: 异步4岛GA + 并行退火SA
- GA部分: 异步4岛模型
- SA部分: 不同岛使用不同温度参数，定期交换解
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
class GASAAsync4TemperingConfig:
    """GA+SA异步4岛+并行退火配置"""
    # GA配置
    num_islands: int = 4
    sub_pop_size: int = 25
    mutation_rate: float = 0.05
    elite_ratio: float = 0.1
    migration_interval: int = 10
    migration_size: int = 1
    
    # SA并行退火配置（使用基线配置）
    base_temp: float = 1000.0
    temp_multipliers: List[float] = None  # 每个岛的温度倍数
    cooling_rate: float = 0.995
    min_temp: float = 0.01
    iters_per_temp: int = 200
    
    # 交换间隔
    exchange_interval: int = 30  # 每隔多少代交换解
    
    def __post_init__(self):
        if self.temp_multipliers is None:
            # 4个岛：高温、中高温、中低温、低温
            self.temp_multipliers = [2.0, 1.5, 1.0, 0.5]


@njit(parallel=True, cache=True, fastmath=True)
def parallel_evaluate_fitness(population: np.ndarray, dist_matrix: np.ndarray) -> np.ndarray:
    """并行评估种群适应度"""
    pop_size = population.shape[0]
    city_count = population.shape[1]
    fitnesses = np.empty(pop_size, dtype=np.float64)
    
    for i in prange(pop_size):
        route = population[i]
        distance = 0.0
        for j in range(city_count):
            distance += dist_matrix[route[j - 1], route[j]]
        fitnesses[i] = 1.0 / distance
    
    return fitnesses


class AsyncIslandGASATempering:
    """异步岛模型GA+SA（并行退火）"""
    
    def __init__(self, config: GASAAsync4TemperingConfig):
        self.config = config
        self.global_best_route: Optional[List[int]] = None
        self.global_best_distance = float('inf')
        self.history: List[float] = []
        self.islands: List[dict] = []
        
    def run(
        self,
        dist_matrix: np.ndarray,
        generations: int = 800,
        on_generation: Callable[[int, float], None] | None = None,
    ) -> dict:
        """运行并行退火GA+SA"""
        city_count = dist_matrix.shape[0]
        
        # 初始化所有岛，每个岛有不同的SA温度
        for i in range(self.config.num_islands):
            pop = init_population(
                pop_size=self.config.sub_pop_size,
                city_count=city_count,
                dist_matrix=dist_matrix,
                strategy="random",
            )
            temp = self.config.base_temp * self.config.temp_multipliers[i]
            self.islands.append({
                'id': i,
                'population': pop,
                'generation': 0,
                'best_route': None,
                'best_distance': float('inf'),
                'temperature': temp,
                'sa_config': SAConfig(
                    initial_temp=temp,
                    cooling_rate=self.config.cooling_rate,
                    min_temp=self.config.min_temp,
                    iters_per_temp=self.config.iters_per_temp,
                ),
            })
        
        # 异步运行
        for gen in range(generations):
            # 随机选择一个岛进行进化
            island_idx = gen % self.config.num_islands
            island = self.islands[island_idx]
            
            # 该岛进化
            self._evolve_island(island, dist_matrix)
            
            # 定期交换解（并行退火核心）
            if gen > 0 and gen % self.config.exchange_interval == 0:
                self._exchange_solutions(dist_matrix)
            
            # 最后一代对全局最优个体执行SA精修（与基线公平对比）
            if gen == generations - 1:
                optimized_route, optimized_dist, _ = run_sa(
                    self.global_best_route,
                    dist_matrix,
                    SAConfig(
                        initial_temp=self.config.base_temp,
                        cooling_rate=self.config.cooling_rate,
                        min_temp=self.config.min_temp,
                        iters_per_temp=self.config.iters_per_temp,
                    ),
                )
                if optimized_dist < self.global_best_distance:
                    self.global_best_distance = optimized_dist
                    self.global_best_route = optimized_route.copy()
            
            # 检查迁移
            if island['generation'] % self.config.migration_interval == 0:
                self._async_migrate(island_idx, dist_matrix)
            
            # 更新全局最优
            if island['best_distance'] < self.global_best_distance:
                self.global_best_distance = island['best_distance']
                self.global_best_route = island['best_route'].copy()
            
            self.history.append(self.global_best_distance)
            
            if on_generation:
                on_generation(gen, self.global_best_distance)
        
        return {
            'best_route': self.global_best_route,
            'best_distance': self.global_best_distance,
            'history': self.history,
        }
    
    def _evolve_island(self, island: dict, dist_matrix: np.ndarray):
        """进化单个岛"""
        population = island['population']
        
        pop_array = np.array(population, dtype=np.int32)
        fitnesses = parallel_evaluate_fitness(pop_array, dist_matrix)
        
        best_idx = int(np.argmax(fitnesses))
        current_best_dist = 1.0 / fitnesses[best_idx]
        if current_best_dist < island['best_distance']:
            island['best_distance'] = current_best_dist
            island['best_route'] = population[best_idx].copy()
        
        elite_size = max(1, int(self.config.sub_pop_size * self.config.elite_ratio))
        elite_indices = np.argsort(fitnesses)[-elite_size:]
        next_population = [population[int(idx)].copy() for idx in elite_indices]
        
        while len(next_population) < self.config.sub_pop_size:
            p1 = select_parent(population, fitnesses.tolist(), strategy="tournament", tournament_size=3)
            p2 = select_parent(population, fitnesses.tolist(), strategy="tournament", tournament_size=3)
            child = crossover(p1, p2, strategy="ox")
            child = mutate(child, self.config.mutation_rate, strategy="swap")
            next_population.append(child)
        
        island['population'] = next_population
        island['generation'] += 1
    
    def _sa_optimize(self, island: dict, dist_matrix: np.ndarray):
        """对岛的最优个体执行SA优化"""
        if island['best_route'] is None:
            return
        
        optimized_route, optimized_dist, _ = run_sa(
            island['best_route'],
            dist_matrix,
            island['sa_config']
        )
        
        if optimized_dist < island['best_distance']:
            island['best_distance'] = optimized_dist
            island['best_route'] = optimized_route
            # 替换种群中最差个体
            population = island['population']
            pop_array = np.array(population, dtype=np.int32)
            fitnesses = parallel_evaluate_fitness(pop_array, dist_matrix)
            worst_idx = int(np.argmin(fitnesses))
            population[worst_idx] = optimized_route
    
    def _exchange_solutions(self, dist_matrix: np.ndarray):
        """并行退火：相邻温度的岛交换解"""
        # 按温度排序
        sorted_islands = sorted(self.islands, key=lambda x: x['temperature'])
        
        for i in range(len(sorted_islands) - 1):
            island1 = sorted_islands[i]
            island2 = sorted_islands[i + 1]
            
            # 交换最优解
            if island1['best_distance'] > island2['best_distance']:
                # 低温岛（island2）有更好的解，传给高温岛
                island1['best_route'] = island2['best_route'].copy()
                island1['best_distance'] = island2['best_distance']
    
    def _async_migrate(self, island_idx: int, dist_matrix: np.ndarray):
        """异步迁移"""
        n = self.config.num_islands
        island = self.islands[island_idx]
        
        population = island['population']
        pop_array = np.array(population, dtype=np.int32)
        fitnesses = parallel_evaluate_fitness(pop_array, dist_matrix)
        best_idx = int(np.argmax(fitnesses))
        emigrant = population[best_idx].copy()
        
        neighbors = [(island_idx - 1) % n, (island_idx + 1) % n]
        target_idx = random.choice(neighbors)
        target_island = self.islands[target_idx]
        
        target_pop = target_island['population']
        target_array = np.array(target_pop, dtype=np.int32)
        target_fitnesses = parallel_evaluate_fitness(target_array, dist_matrix)
        worst_idx = int(np.argmin(target_fitnesses))
        target_pop[worst_idx] = emigrant


def main():
    """测试并行退火GA+SA"""
    print("=" * 80)
    print("GA+SA Async Island (4) + Parallel Tempering SA")
    print("=" * 80)
    
    cities = load_dataset("berlin52", strict=False)
    dist_matrix = build_distance_matrix(cities)
    
    config = GASAAsync4TemperingConfig(
        num_islands=4,
        sub_pop_size=25,
        exchange_interval=30,
    )
    
    set_seed(42)
    ga = AsyncIslandGASATempering(config)
    
    start = time.perf_counter()
    result = ga.run(dist_matrix, generations=200)
    elapsed = time.perf_counter() - start
    
    print(f"\nTime: {elapsed:.3f}s")
    print(f"Best distance: {result['best_distance']:.2f}")


if __name__ == "__main__":
    main()
