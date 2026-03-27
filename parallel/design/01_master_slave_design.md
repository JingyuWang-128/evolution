# Master-Slave 并行遗传算法设计文档

## 1. 算法原理

### 1.1 模型概述
Master-Slave模型（也称为主从模型或全局并行模型）是遗传算法并行化中最直接的实现方式。在该模型中：
- **Master进程**：负责执行遗传算法的主要控制流程，包括选择、交叉、变异等操作
- **Slave线程**：并行计算种群中各个个体的适应度值

### 1.2 并行化策略
遗传算法中最耗时的操作是适应度评估（Fitness Evaluation）。在TSP问题中，计算每个个体（路径）的总距离需要O(n)时间，其中n为城市数量。当种群规模较大时，这一操作成为性能瓶颈。

Master-Slave模型通过以下方式并行化：
1. Master维护完整的种群
2. 每代进化时，Master将种群划分为多个子集
3. 多个Slave线程并行计算各自子集的适应度
4. Master收集结果后继续执行选择、交叉、变异

### 1.3 数据流程图

```
┌─────────────────────────────────────────────────────────────────┐
│                         Master Process                          │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────────┐ │
│  │ Initialize  │───>│   Evaluate  │───>│ Selection/Crossover │ │
│  │  Population │    │  Fitness    │    │      /Mutate        │ │
│  └─────────────┘    └──────┬──────┘    └─────────────────────┘ │
│                            │                                     │
└────────────────────────────┼─────────────────────────────────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
              ▼              ▼              ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│   Slave Thread  │ │   Slave Thread  │ │   Slave Thread  │
│   (prange 0)    │ │   (prange 1)    │ │   (prange N-1)  │
│                 │ │                 │ │                 │
│ for i in range: │ │ for i in range: │ │ for i in range: │
│   fitness[i] =  │ │   fitness[i] =  │ │   fitness[i] =  │
│   calc_dist()   │ │   calc_dist()   │ │   calc_dist()   │
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘
         │                   │                   │
         └───────────────────┼───────────────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  Gather Results │
                    │  fitness[]      │
                    └─────────────────┘
```

### 1.4 线程通信机制

由于采用Numba的`prange`进行并行化，线程间通信通过共享内存实现：

1. **输入数据**：距离矩阵`dist_matrix`（只读，所有线程共享）
2. **输出数据**：适应度数组`fitnesses`（每个线程写入不同索引）
3. **同步机制**：`prange`隐式屏障（barrier）确保所有线程完成后Master继续

```python
# 伪代码示意
@njit(parallel=True)
def parallel_fitness_evaluation(population, dist_matrix):
    n = len(population)
    fitnesses = np.empty(n)
    # prange自动将循环分配给多个线程
    for i in prange(n):
        fitnesses[i] = 1.0 / route_distance(population[i], dist_matrix)
    return fitnesses
```

## 2. 负载均衡分析

### 2.1 任务特性
适应度计算任务具有以下特点：
- **计算均匀性**：每个个体的适应度计算复杂度相同（都是O(n)）
- **无数据依赖**：个体间适应度计算相互独立
- **内存访问模式**：顺序访问距离矩阵，缓存友好

### 2.2 负载均衡策略
由于任务均匀，采用**静态调度（Static Scheduling）**即可实现良好的负载均衡：
- 将种群均匀划分为P个块（P为线程数）
- 每个线程处理N/P个个体
- 无需动态任务分配，减少调度开销

### 2.3 理论加速比

设：
- $T_s$：串行执行时间
- $T_p$：并行执行时间
- $P$：处理器数量
- $f$：串行部分比例（Master操作占比）

根据Amdahl定律：
$$S = \frac{T_s}{T_p} = \frac{1}{f + \frac{1-f}{P}}$$

在典型TSP-GA中：
- 适应度评估占约70-80%时间
- 选择、交叉、变异占约20-30%时间
- 因此$f \approx 0.2$，理论最大加速比约为4-5倍（8线程时）

## 3. 伪代码实现

### 3.1 核心并行适应度评估

```python
from numba import njit, prange
import numpy as np

@njit(parallel=True, cache=True)
def parallel_evaluate_fitness(
    population: np.ndarray,  # shape: (pop_size, city_count)
    dist_matrix: np.ndarray  # shape: (city_count, city_count)
) -> np.ndarray:
    """
    并行评估种群中所有个体的适应度。
    
    Args:
        population: 种群矩阵，每行代表一个个体（路径）
        dist_matrix: 城市间距离矩阵
    
    Returns:
        fitnesses: 适应度数组，fitnesses[i] = 1/distance
    """
    pop_size = population.shape[0]
    fitnesses = np.empty(pop_size, dtype=np.float64)
    
    # prange自动并行化循环
    for i in prange(pop_size):
        route = population[i]
        distance = 0.0
        # 计算路径总距离
        for j in range(len(route)):
            from_city = route[j - 1]  # 循环处理，route[-1]为最后一个城市
            to_city = route[j]
            distance += dist_matrix[from_city, to_city]
        
        fitnesses[i] = 1.0 / distance
    
    return fitnesses
```

### 3.2 Master-Slave GA主循环

```python
class MasterSlaveGA:
    def __init__(self, config: GAConfig, num_threads: int = 4):
        self.config = config
        self.num_threads = num_threads
        set_num_threads(num_threads)  # 设置Numba线程数
    
    def run(self, dist_matrix: np.ndarray, generations: int) -> GAResult:
        # 初始化种群（串行）
        population = init_population(
            self.config.pop_size,
            dist_matrix.shape[0],
            dist_matrix,
            self.config.initializer
        )
        
        history = []
        global_best_dist = float('inf')
        global_best_route = None
        
        for gen in range(generations):
            # ========== 并行阶段：适应度评估 ==========
            # 转换为numpy数组以便Numba处理
            pop_array = np.array(population)
            fitnesses = parallel_evaluate_fitness(pop_array, dist_matrix)
            distances = 1.0 / fitnesses
            
            # 更新全局最优（串行）
            current_best_idx = np.argmin(distances)
            current_best_dist = distances[current_best_idx]
            if current_best_dist < global_best_dist:
                global_best_dist = current_best_dist
                global_best_route = population[current_best_idx].copy()
            history.append(global_best_dist)
            
            # ========== 串行阶段：遗传操作 ==========
            # 精英保留
            elite_indices = np.argsort(fitnesses)[-elite_size:]
            next_population = [population[i].copy() for i in elite_indices]
            
            # 生成新一代
            while len(next_population) < self.config.pop_size:
                p1 = select_parent(population, fitnesses, self.config.selection)
                p2 = select_parent(population, fitnesses, self.config.selection)
                child = crossover(p1, p2, self.config.crossover)
                child = mutate(child, self.config.mutation_rate, self.config.mutation)
                next_population.append(child)
            
            population = next_population
        
        return GAResult(history, global_best_route, global_best_dist)
```

## 4. 性能优化考虑

### 4.1 内存布局优化
- 将种群从列表转换为连续的NumPy数组
- 确保距离矩阵在内存中连续存储
- 避免在并行区域内进行动态内存分配

### 4.2 缓存优化
- 距离矩阵按行优先存储，与访问模式匹配
- 个体（路径）以城市索引数组形式存储
- 预计算常用值（如种群大小、城市数量）

### 4.3 线程数选择
- 默认使用`numba.get_num_threads()`获取系统线程数
- 可通过环境变量`NUMBA_NUM_THREADS`控制
- 建议根据实际CPU核心数调整

## 5. 复杂度分析

| 操作 | 串行复杂度 | 并行复杂度 | 通信开销 |
|------|-----------|-----------|---------|
| 适应度评估 | O(P×N²) | O(P×N²/T) | O(P) |
| 选择 | O(P log P) | O(P log P) | 无 |
| 交叉 | O(P×N) | O(P×N) | 无 |
| 变异 | O(P×N) | O(P×N) | 无 |

其中：P=种群大小，N=城市数量，T=线程数

## 6. 适用场景

Master-Slave模型最适合：
- 适应度计算代价高的问题（如TSP、复杂函数优化）
- 种群规模较大的情况（>100）
- 多核共享内存系统
- 需要保持全局最优解一致性的场景
