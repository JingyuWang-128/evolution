"""
Asynchronous Island Model Parallel Genetic Algorithm for TSP

实现异步岛模型并行GA，消除同步屏障，各岛独立进化。
使用Numba prange实现岛内适应度评估并行。
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, List, Optional

import numpy as np
from numba import njit, prange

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
class AsyncIslandConfig:
    """异步岛配置"""
    sub_pop_size: int = 25
    mutation_rate: float = 0.05
    elite_ratio: float = 0.1
    selection: str = "tournament"
    tournament_size: int = 3
    crossover: str = "ox"
    mutation: str = "swap"
    initializer: str = "random"
    migration_interval: int = 10
    migration_size: int = 1


@dataclass
class AsyncIslandModelConfig:
    """异步岛模型整体配置"""
    num_islands: int = 4
    island_config: AsyncIslandConfig = None
    topology: str = "ring"
    async_interval: int = 5  # 异步检查间隔


@njit(parallel=True, cache=True, fastmath=True)
def parallel_evaluate_fitness(
    population: np.ndarray,
    dist_matrix: np.ndarray
) -> np.ndarray:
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


class AsyncIsland:
    """
    异步岛模型中的单个岛。
    """
    
    def __init__(self, island_id: int, config: AsyncIslandConfig, dist_matrix: np.ndarray):
        self.id = island_id
        self.config = config
        self.dist_matrix = dist_matrix
        self.city_count = dist_matrix.shape[0]
        
        # 种群数据
        self.population: List[List[int]] = []
        self.fitnesses: np.ndarray = np.array([])
        self.best_route: Optional[List[int]] = None
        self.best_distance = float('inf')
        self.generation = 0
        
        # 异步通信缓冲区
        self.emigrants: List[List[int]] = []
        self.immigrants: List[List[int]] = []
        
    def initialize(self):
        """初始化种群"""
        self.population = init_population(
            pop_size=self.config.sub_pop_size,
            city_count=self.city_count,
            dist_matrix=self.dist_matrix,
            strategy=self.config.initializer,
        )
    
    def evaluate_fitness(self):
        """评估种群适应度（并行）"""
        pop_array = np.array(self.population, dtype=np.int32)
        self.fitnesses = parallel_evaluate_fitness(pop_array, self.dist_matrix)
        
        # 更新最优
        best_idx = int(np.argmax(self.fitnesses))
        current_best_dist = 1.0 / self.fitnesses[best_idx]
        
        if current_best_dist < self.best_distance:
            self.best_distance = current_best_dist
            self.best_route = self.population[best_idx].copy()
    
    def evolve_one_generation(self):
        """进化一代"""
        # 评估适应度
        self.evaluate_fitness()
        
        # 遗传操作
        self._create_next_generation()
        
        self.generation += 1
    
    def _create_next_generation(self):
        """创建下一代"""
        elite_size = max(1, int(self.config.sub_pop_size * self.config.elite_ratio))
        elite_indices = np.argsort(self.fitnesses)[-elite_size:]
        next_population = [self.population[int(idx)].copy() for idx in elite_indices]
        
        while len(next_population) < self.config.sub_pop_size:
            p1 = select_parent(
                self.population,
                self.fitnesses.tolist(),
                strategy=self.config.selection,
                tournament_size=self.config.tournament_size,
            )
            p2 = select_parent(
                self.population,
                self.fitnesses.tolist(),
                strategy=self.config.selection,
                tournament_size=self.config.tournament_size,
            )
            child = crossover(p1, p2, strategy=self.config.crossover)
            child = mutate(child, self.config.mutation_rate, strategy=self.config.mutation)
            next_population.append(child)
        
        self.population = next_population
    
    def get_emigrants(self, num: int = 1) -> List[List[int]]:
        """选择迁出的个体（最优）"""
        if len(self.fitnesses) == 0:
            self.evaluate_fitness()
        if len(self.fitnesses) == 0:
            return []
        best_indices = np.argsort(self.fitnesses)[-num:]
        return [self.population[int(idx)].copy() for idx in best_indices]
    
    def accept_immigrants(self, immigrants: List[List[int]]):
        """接受移民，替换最差个体"""
        if not immigrants or len(self.population) == 0:
            return
        
        # 确保有适应度数据
        if len(self.fitnesses) == 0:
            self.evaluate_fitness()
        
        # 替换最差个体
        num_to_replace = min(len(immigrants), len(self.population) // 4)
        if num_to_replace > 0 and len(self.fitnesses) > 0:
            worst_indices = np.argsort(self.fitnesses)[:num_to_replace]
            
            for i, idx in enumerate(worst_indices):
                if i < len(immigrants):
                    self.population[int(idx)] = immigrants[i]


class AsyncIslandModelParallelGA:
    """
    异步岛模型并行GA管理器。
    使用串行方式模拟异步行为，避免线程问题。
    """
    
    def __init__(self, config: AsyncIslandModelConfig):
        self.config = config
        self.islands: List[AsyncIsland] = []
        self.global_best_route: Optional[List[int]] = None
        self.global_best_distance = float('inf')
        self.history: List[float] = []
        
    def initialize(self, dist_matrix: np.ndarray):
        """初始化所有岛"""
        island_cfg = self.config.island_config or AsyncIslandConfig()
        
        for i in range(self.config.num_islands):
            island = AsyncIsland(i, island_cfg, dist_matrix)
            island.initialize()
            self.islands.append(island)
    
    def run(
        self,
        dist_matrix: np.ndarray,
        generations: int = 800,
        on_generation: Callable[[int, float], None] | None = None,
    ) -> GAResult:
        """
        运行异步岛模型GA（串行模拟异步行为）。
        
        Args:
            dist_matrix: 距离矩阵
            generations: 总代数
            on_generation: 每代回调
        
        Returns:
            GAResult: 优化结果
        """
        self.initialize(dist_matrix)
        
        # 为每个岛记录上次迁移代数
        last_migration = [0] * len(self.islands)
        
        # 获取迁移间隔
        migration_interval = self.config.island_config.migration_interval if self.config.island_config else 10
        
        # 异步运行：每个岛独立进化，不定期迁移
        for gen in range(generations):
            # 随机选择一个岛进行多代进化（模拟异步）
            island_idx = gen % len(self.islands)
            island = self.islands[island_idx]
            
            # 该岛进化 async_interval 代
            for _ in range(self.config.async_interval):
                island.evolve_one_generation()
            
            # 检查该岛是否需要迁移
            if island.generation - last_migration[island_idx] >= migration_interval:
                self._async_migrate(island_idx)
                last_migration[island_idx] = island.generation
            
            # 更新全局最优
            self._update_global_best()
            self.history.append(self.global_best_distance)
            
            if on_generation:
                on_generation(gen, self.global_best_distance)
        
        # 最终更新全局最优
        self._update_global_best()
        
        if self.global_best_route is None:
            raise RuntimeError("Async Island Model GA did not produce a valid route.")
        
        return GAResult(
            history=self.history,
            best_route=self.global_best_route,
            best_distance=self.global_best_distance,
        )
    
    def _async_migrate(self, source_idx: int):
        """异步迁移：从source岛向邻居迁移"""
        n = len(self.islands)
        source = self.islands[source_idx]
        
        # 获取迁出个体
        emigrants = source.get_emigrants(self.config.island_config.migration_size if self.config.island_config else 1)
        
        if not emigrants:
            return
        
        # 环状拓扑：发送给左右邻居
        neighbors = [(source_idx - 1) % n, (source_idx + 1) % n]
        
        for neighbor_idx in neighbors:
            self.islands[neighbor_idx].accept_immigrants(emigrants)
    
    def _update_global_best(self):
        """更新全局最优解"""
        for island in self.islands:
            if island.best_distance < self.global_best_distance:
                self.global_best_distance = island.best_distance
                self.global_best_route = island.best_route.copy() if island.best_route else None


def main():
    """测试异步岛模型"""
    print("=" * 80)
    print("Asynchronous Island Model Parallel GA Test")
    print("=" * 80)
    
    cities = load_dataset("berlin52", strict=False)
    dist_matrix = build_distance_matrix(cities)
    
    # 测试不同岛数量
    for num_islands in [2, 4]:
        print(f"\n--- Testing {num_islands} islands ---")
        
        island_config = AsyncIslandConfig(sub_pop_size=25, mutation_rate=0.05, elite_ratio=0.1)
        config = AsyncIslandModelConfig(
            num_islands=num_islands,
            island_config=island_config,
            async_interval=5,
            topology="ring",
        )
        
        set_seed(42)
        ga = AsyncIslandModelParallelGA(config)
        
        start = time.perf_counter()
        result = ga.run(dist_matrix, generations=200)
        elapsed = time.perf_counter() - start
        
        print(f"Time: {elapsed:.3f}s")
        print(f"Best distance: {result.best_distance:.2f}")


if __name__ == "__main__":
    main()
