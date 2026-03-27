# GA+SA混合算法并行化设计文档

## 1. 算法原理

### 1.1 混合算法概述
GA+SA混合算法结合了遗传算法的全局搜索能力和模拟退火算法的局部精细搜索能力：
- **GA阶段**：在解空间中进行全局探索，找到优质解区域
- **SA阶段**：对GA找到的解进行局部优化，精细搜索邻域

### 1.2 并行化动机
混合算法的计算热点：
1. **GA适应度评估**：O(P×N²)，种群规模大时耗时
2. **SA内循环**：O(T×I×N)，温度步数×每温迭代×城市数
3. **2-opt优化**：O(N²)的邻域搜索

并行化目标：同时加速GA和SA阶段。

### 1.3 两种并行策略
本文档设计两种并行策略：
1. **策略一：岛内SA并行化** - 在岛模型框架内并行化SA
2. **策略二：并行回火SA** - 使用多温度链并行化SA

## 2. 策略一：岛内SA并行化

### 2.1 设计思想
在岛模型的每个岛内，当GA阶段完成后，使用多线程并行执行SA优化：
- 每个岛独立运行GA
- GA结束后，岛内多个线程并行执行SA
- SA从不同初始解出发，搜索不同邻域

### 2.2 架构图

```
┌─────────────────────────────────────────────────────────────────────┐
│                    岛内SA并行化架构                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                      Island 0                               │   │
│  │  ┌─────────────┐    ┌─────────────┐    ┌─────────────────┐ │   │
│  │  │   GA Phase  │───>│  Best Route │───>│  Parallel SA    │ │   │
│  │  │  (Serial)   │    │  (1个体)    │    │  (Multi-thread) │ │   │
│  │  └─────────────┘    └──────┬──────┘    └─────────────────┘ │   │
│  │                            │              │    │    │      │   │
│  │                            ▼              ▼    ▼    ▼      │   │
│  │                      ┌──────────┐    ┌─────┐┌─────┐┌─────┐ │   │
│  │                      │  Split   │    │SA 0 ││SA 1 ││SA T │ │   │
│  │                      │  Route   │    │     ││     ││     │ │   │
│  │                      │Variants  │    │prange│prange│prange│ │   │
│  │                      └──────────┘    └─────┘└─────┘└─────┘ │   │
│  │                                         │    │    │        │   │
│  │                                         ▼    ▼    ▼        │   │
│  │                                    ┌─────────────────┐     │   │
│  │                                    │  Select Best    │     │   │
│  │                                    │  from SA Results│     │   │
│  │                                    └─────────────────┘     │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                      Island 1 (同上结构)                     │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                      Island N-1 (同上结构)                   │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.3 SA并行化方案

#### 方案A：多起点并行SA
从同一个GA最优解生成多个变体，每个线程从一个变体开始SA：

```python
def parallel_sa_multi_start(route, dist_matrix, num_threads=4):
    """
    多起点并行SA：从同一解的不同变体开始。
    """
    # 生成多个初始解变体
    variants = [perturb_route(route, strength=i*0.1) 
                for i in range(num_threads)]
    
    results = [None] * num_threads
    
    # 并行执行SA
    @njit(parallel=True)
    def run_all_sa():
        for i in prange(num_threads):
            results[i] = run_sa(variants[i], dist_matrix, sa_config)
    
    run_all_sa()
    
    # 返回最优结果
    best_idx = np.argmin([r[1] for r in results])
    return results[best_idx]
```

#### 方案B：分温度并行SA（推荐）
将SA的温度范围划分为多个区间，每个线程负责一个区间：

```python
def parallel_sa_temperature_segments(route, dist_matrix, num_threads=4):
    """
    分温度段并行SA：每个线程处理不同的温度范围。
    """
    base_config = SAConfig(
        initial_temp=1000.0,
        min_temp=0.01,
        cooling_rate=0.995
    )
    
    # 划分温度段
    temps = np.logspace(
        np.log10(base_config.initial_temp),
        np.log10(base_config.min_temp),
        num_threads + 1
    )
    
    configs = []
    for i in range(num_threads):
        cfg = SAConfig(
            initial_temp=temps[i],
            min_temp=temps[i+1],
            cooling_rate=base_config.cooling_rate
        )
        configs.append(cfg)
    
    # 并行执行各温度段
    results = [None] * num_threads
    
    @njit(parallel=True)
    def run_segmented_sa():
        for i in prange(num_threads):
            results[i] = run_sa(route, dist_matrix, configs[i])
    
    run_segmented_sa()
    
    # 选择最优
    best_idx = np.argmin([r[1] for r in results])
    return results[best_idx]
```

### 2.4 伪代码实现

```python
class IslandGA_SA_Parallel:
    """
    岛内SA并行化的岛模型GA+SA混合算法。
    """
    
    def __init__(self, config: IslandSAConfig):
        self.config = config
        self.islands = []
        
    def run(self, dist_matrix, generations=800):
        # 阶段1：岛模型GA（各岛独立）
        for gen in range(generations):
            for island in self.islands:
                island.evolve_one_generation(dist_matrix)
            
            if gen % self.config.migration_interval == 0:
                self._migrate()
        
        # 阶段2：岛内并行SA优化
        for island in self.islands:
            # 获取GA最优解
            ga_best = island.best_route
            
            # 并行SA优化
            sa_result = self._parallel_sa_in_island(
                ga_best, 
                dist_matrix,
                self.config.sa_threads_per_island
            )
            
            # 更新岛的最优解
            island.best_route = sa_result[0]
            island.best_distance = sa_result[1]
        
        # 返回全局最优
        return self._get_global_best()
    
    @njit(parallel=True)
    def _parallel_sa_in_island(self, route, dist_matrix, num_threads):
        """
        使用Numba prange并行执行多个SA。
        """
        n = len(route)
        results = np.empty((num_threads, n), dtype=np.int32)
        distances = np.empty(num_threads, dtype=np.float64)
        
        # 生成变体
        variants = []
        for t in range(num_threads):
            variant = route.copy()
            # 每个变体有不同的扰动
            for _ in range(t + 1):
                i, j = np.random.randint(0, n, 2)
                variant[i], variant[j] = variant[j], variant[i]
            variants.append(variant)
        
        # 并行SA
        for t in prange(num_threads):
            best_route, best_dist, _ = run_sa(
                variants[t], 
                dist_matrix,
                self.config.sa_config
            )
            results[t] = best_route
            distances[t] = best_dist
        
        # 选择最优
        best_idx = np.argmin(distances)
        return results[best_idx], distances[best_idx]
```

## 3. 策略二：并行回火SA（Parallel Tempering SA）

### 3.1 设计思想
并行回火（Parallel Tempering）是一种MCMC方法，在GA+SA中用于：
- 同时维护多个温度链
- 高温链探索全局，低温链精细搜索
- 定期交换相邻链的解

### 3.2 架构图

```
┌─────────────────────────────────────────────────────────────────────┐
│                    并行回火SA架构                                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                      GA Phase                               │   │
│  │                   (Global Search)                           │   │
│  │                      │                                      │   │
│  │                      ▼                                      │   │
│  │              ┌───────────────┐                              │   │
│  │              │  Best Route   │                              │   │
│  │              │   from GA     │                              │   │
│  │              └───────┬───────┘                              │   │
│  │                      │                                      │   │
│  └──────────────────────┼──────────────────────────────────────┘   │
│                         │                                          │
│                         ▼                                          │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │              Parallel Tempering SA Phase                    │   │
│  │                                                             │   │
│  │   ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐    │   │
│  │   │ Chain 0 │   │ Chain 1 │   │ Chain 2 │   │ Chain K │    │   │
│  │   │ T=1000  │   │ T=500   │   │ T=100   │   │ T=10    │    │   │
│  │   │ (High)  │   │         │   │         │   │ (Low)   │    │   │
│  │   └────┬────┘   └────┬────┘   └────┬────┘   └────┬────┘    │   │
│  │        │             │             │             │          │   │
│  │        └─────────────┴─────────────┴─────────────┘          │   │
│  │                      │                                       │   │
│  │                      ▼                                       │   │
│  │              ┌───────────────┐                               │   │
│  │              │  Swap Proposals│                               │   │
│  │              │  (Metropolis)  │                               │   │
│  │              └───────┬───────┘                               │   │
│  │                      │                                       │   │
│  │              Accept? │ Accept? │ Accept?                     │   │
│  │                 Yes  │   Yes   │   No                        │   │
│  │                      ▼                                       │   │
│  │              ┌───────────────┐                               │   │
│  │              │  Swap Routes  │                               │   │
│  │              │  Between Adj. │                               │   │
│  │              │   Chains      │                               │   │
│  │              └───────────────┘                               │   │
│  │                                                             │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
│                         │                                          │
│                         ▼                                          │
│              ┌─────────────────────┐                               │
│              │  Select Best from   │                               │
│              │  Coldest Chain (K)  │                               │
│              └─────────────────────┘                               │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 3.3 回火交换准则
两个相邻链i和j（温度$T_i > T_j$）交换解的概率：

$$P_{accept} = \min\left(1, \exp\left(\Delta E \cdot \left(\frac{1}{T_i} - \frac{1}{T_j}\right)\right)\right)$$

其中$\Delta E = E_j - E_i$是能量（距离）差。

### 3.4 伪代码实现

```python
class ParallelTemperingSA:
    """
    并行回火模拟退火算法。
    """
    
    def __init__(self, config: PTSConfig):
        self.config = config
        self.num_chains = config.num_chains
        self.temperatures = np.logspace(
            np.log10(config.max_temp),
            np.log10(config.min_temp),
            self.num_chains
        )
        
    @njit(parallel=True)
    def run(self, initial_route, dist_matrix, iterations=1000):
        """
        执行并行回火SA。
        """
        n = len(initial_route)
        
        # 初始化各温度链
        routes = np.empty((self.num_chains, n), dtype=np.int32)
        energies = np.empty(self.num_chains, dtype=np.float64)
        
        for c in prange(self.num_chains):
            routes[c] = initial_route.copy()
            energies[c] = route_distance(initial_route, dist_matrix)
        
        # 主循环
        for iter in range(iterations):
            # 各链独立执行SA步骤
            for c in prange(self.num_chains):
                # 生成邻域解
                i, j = np.random.randint(0, n, 2)
                if i > j:
                    i, j = j, i
                
                # 2-opt邻域
                new_route = routes[c].copy()
                new_route[i:j] = new_route[i:j][::-1]
                new_energy = route_distance(new_route, dist_matrix)
                
                # Metropolis准则
                delta = new_energy - energies[c]
                if delta < 0 or np.random.random() < np.exp(-delta / self.temperatures[c]):
                    routes[c] = new_route
                    energies[c] = new_energy
            
            # 回火交换（每隔一定迭代）
            if iter % self.config.swap_interval == 0:
                self._attempt_swaps(routes, energies)
        
        # 返回最低温链的结果
        return routes[-1], energies[-1]
    
    def _attempt_swaps(self, routes, energies):
        """
        尝试相邻链之间的交换。
        """
        for i in range(self.num_chains - 1):
            j = i + 1
            
            # 计算接受概率
            delta_e = energies[j] - energies[i]
            beta_diff = (1.0 / self.temperatures[j] - 
                        1.0 / self.temperatures[i])
            accept_prob = np.exp(delta_e * beta_diff)
            
            if np.random.random() < accept_prob:
                # 交换解
                routes[i], routes[j] = routes[j].copy(), routes[i].copy()
                energies[i], energies[j] = energies[j], energies[i]


class GA_ParallelTemperingHybrid:
    """
    GA + 并行回火SA混合算法。
    """
    
    def __init__(self, ga_config, pt_config):
        self.ga = MasterSlaveGA(ga_config)
        self.pt_sa = ParallelTemperingSA(pt_config)
        
    def run(self, dist_matrix, generations=800, sa_iterations=1000):
        # GA阶段
        ga_result = self.ga.run(dist_matrix, generations)
        
        # 并行回火SA阶段
        pt_result = self.pt_sa.run(
            ga_result.best_route,
            dist_matrix,
            sa_iterations
        )
        
        return pt_result
```

## 4. 两种策略对比

| 特性 | 岛内SA并行化 | 并行回火SA |
|------|-------------|-----------|
| 并行粒度 | 粗粒度（岛级） | 细粒度（链级） |
| 通信频率 | 低（仅迁移） | 中（定期交换） |
| 探索能力 | 中（依赖GA多样性） | 高（多温度探索） |
| 实现复杂度 | 中 | 高 |
| 适用场景 | 岛模型框架 | 需要强探索能力 |
| 加速比 | 接近线性 | 超线性可能 |

## 5. 性能优化建议

### 5.1 岛内SA并行化优化
1. **动态线程分配**：根据岛的大小动态调整SA线程数
2. **提前终止**：SA解不再改善时提前停止
3. **结果缓存**：缓存SA结果避免重复计算

### 5.2 并行回火SA优化
1. **自适应温度**：根据接受率动态调整温度
2. **选择性交换**：只在特定链之间交换
3. **混合精度**：高温链使用低精度加速

## 6. 复杂度分析

### 6.1 时间复杂度

| 阶段 | 串行 | 岛内SA并行 | 并行回火SA |
|------|------|-----------|-----------|
| GA | O(G×P×N²) | O(G×P×N²/T) | O(G×P×N²/T) |
| SA | O(S×I×N) | O(S×I×N/K) | O(S×I×N/K) |
| 交换 | 0 | O(M×N) | O(S×N/K) |

其中：G=代数, P=种群大小, N=城市数, T=GA线程数, S=SA迭代, I=每温迭代, K=SA线程数, M=迁移次数

### 6.2 空间复杂度
- 岛内SA并行：O(P×N + K×N) = O((P+K)×N)
- 并行回火SA：O(P×N + C×N) = O((P+C)×N)，C=链数
