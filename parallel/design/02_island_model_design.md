# 岛模型（Island Model）并行遗传算法设计文档

## 1. 算法原理

### 1.1 模型概述
岛模型（Island Model）是一种粗粒度并行遗传算法模型，也称为多群体模型或分布式模型。该模型将种群划分为多个子种群（称为"岛"），每个岛独立进化，周期性地进行个体迁移（Migration）。

### 1.2 核心概念
- **岛（Island）**：独立的子种群，在每个岛上运行完整的GA流程
- **迁移（Migration）**：岛之间交换个体的过程
- **迁移率（Migration Rate）**：每代迁移的个体数量
- **迁移间隔（Migration Interval）**：两次迁移之间的代数
- **拓扑结构（Topology）**：岛之间的连接方式（如环状、网格、全连接）

### 1.3 并行化优势
1. **增加多样性**：各岛独立进化，维持不同区域的搜索
2. **减少通信**：仅在迁移时通信，通信开销低
3. **可扩展性**：适合大规模并行（多机、多节点）
4. **超线性加速**：通过迁移引入新基因，可能获得比串行更好的解

### 1.4 数据流程图

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Generation t                                │
└─────────────────────────────────────────────────────────────────────┘

    ┌──────────────┐      ┌──────────────┐      ┌──────────────┐
    │   Island 0   │      │   Island 1   │      │   Island N-1 │
    │  ┌────────┐  │      │  ┌────────┐  │      │  ┌────────┐  │
    │  │  Pop   │  │      │  │  Pop   │  │      │  │  Pop   │  │
    │  │  Size  │  │      │  │  Size  │  │      │  │  Size  │  │
    │  │   P/N  │  │      │  │   P/N  │  │      │  │   P/N  │  │
    │  └────┬───┘  │      │  └────┬───┘  │      │  └────┬───┘  │
    │       │      │      │       │      │      │       │      │
    │  ┌────▼───┐  │      │  ┌────▼───┐  │      │  ┌────▼───┐  │
    │  │ Select │  │      │  │ Select │  │      │  │ Select │  │
    │  │ Xover  │  │      │  │ Xover  │  │      │  │ Xover  │  │
    │  │ Mutate │  │      │  │ Mutate │  │      │  │ Mutate │  │
    │  └────┬───┘  │      │  └────┬───┘  │      │  └────┬───┘  │
    │       │      │      │       │      │      │       │      │
    │  ┌────▼───┐  │      │  ┌────▼───┐  │      │  ┌────▼───┐  │
    │  │  Next  │  │      │  │  Next  │  │      │  │  Next  │  │
    │  │  Gen   │  │      │  │  Gen   │  │      │  │  Gen   │  │
    │  └────┬───┘  │      │  └────┬───┘  │      │  └────┬───┘  │
    └───────┼──────┘      └───────┼──────┘      └───────┼──────┘
            │                     │                     │
            │    ┌────────────────┼────────────────┐    │
            │    │                │                │    │
            ▼    ▼                ▼                ▼    ▼
    ┌─────────────────────────────────────────────────────────────┐
    │                    Migration (if interval met)              │
    │  ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐  │
    │  │Island 0 │<──>│Island 1 │<──>│  ...    │<──>│Island N-1│  │
    │  │ (best)  │    │ (best)  │    │         │    │  (best)  │  │
    │  └─────────┘    └─────────┘    └─────────┘    └─────────┘  │
    │                    Ring Topology                            │
    └─────────────────────────────────────────────────────────────┘
```

## 2. 迁移策略设计

### 2.1 迁移拓扑结构
采用**环状拓扑（Ring Topology）**，原因：
- 简单高效，易于实现
- 每个岛只需与两个邻居通信
- 基因可逐步传播到所有岛
- 通信开销低：O(N) vs 全连接的O(N²)

```
┌─────────┐     ┌─────────┐     ┌─────────┐     ┌─────────┐
│Island 0 │<──>│Island 1 │<──>│Island 2 │<──>│Island 3 │
│         │     │         │     │         │     │         │
└────┬────┘     └────┬────┘     └────┬────┘     └────┬────┘
     │               │               │               │
     └───────────────┴───────────────┴───────────────┘
                    Ring Structure
```

### 2.2 迁移选择策略
- **迁出策略**：选择每个岛的最优个体（Elitist Migration）
- **迁入策略**：替换最差的个体（Worst Replacement）
- **迁移数量**：每岛迁出1-2个个体

### 2.3 迁移间隔
- 固定间隔：每M代迁移一次（如M=10）
- 自适应间隔：根据种群多样性动态调整
- 本项目采用固定间隔，简化实现

## 3. 线程通信机制

### 3.1 共享内存模型
在单机上使用多线程实现岛模型：
- 每个岛由一个线程管理
- 岛间通过共享内存交换个体
- 使用线程锁保护迁移操作

### 3.2 通信流程
```python
# 伪代码：迁移操作
class Island:
    def migrate(self, neighbors, migration_size=1):
        # 选择最优个体迁出
        emigrants = self.select_best(migration_size)
        
        # 发送给邻居（通过共享队列）
        for neighbor in neighbors:
            neighbor.receive_queue.put(emigrants)
        
        # 接收来自邻居的个体
        immigrants = []
        while not self.receive_queue.empty():
            immigrants.extend(self.receive_queue.get())
        
        # 用移民替换最差个体
        if immigrants:
            self.replace_worst(immigrants)
```

### 3.3 同步机制
- **代际同步**：所有岛完成一代后，检查是否需要迁移
- **迁移同步**：迁移操作需要加锁，防止数据竞争
- **屏障（Barrier）**：确保所有岛同时开始/结束迁移

## 4. 负载均衡分析

### 4.1 任务分配
- 每个岛独立运行，任务天然均衡
- 岛大小相同，计算量相等
- 无需动态负载均衡

### 4.2 通信开销
设：
- $N$：岛数量
- $M$：迁移间隔
- $K$：每次迁移个体数
- $G$：总代数

总迁移次数 = $G/M$
每次迁移通信量 = $O(K \times N)$（环状拓扑）
总通信开销 = $O(G \times K \times N / M)$

### 4.3 理论加速比
岛模型的加速比受以下因素影响：
1. **并行度**：N个岛可获得近N倍加速（理想情况）
2. **通信开销**：迁移引入的额外时间
3. **收敛速度**：多岛可能更快收敛到优质解

理论加速比：
$$S = \frac{T_{serial}}{T_{island}} \approx N \times \frac{G_{serial}}{G_{island}}$$

其中$G_{serial}/G_{island}$可能大于1（超线性加速）。

## 5. 伪代码实现

### 5.1 岛类定义

```python
class Island:
    """
    岛模型中的单个岛，独立运行GA。
    """
    
    def __init__(self, island_id: int, config: IslandConfig):
        self.id = island_id
        self.config = config
        self.population = []
        self.fitnesses = []
        self.best_route = None
        self.best_distance = float('inf')
        self.generation = 0
        self.receive_queue = Queue()  # 接收移民的队列
        
    def initialize(self, dist_matrix: np.ndarray):
        """初始化种群"""
        self.population = init_population(
            self.config.sub_pop_size,
            dist_matrix.shape[0],
            dist_matrix,
            self.config.initializer
        )
    
    def evolve_one_generation(self, dist_matrix: np.ndarray):
        """进化一代"""
        # 评估适应度（使用并行评估）
        self.fitnesses = parallel_evaluate_fitness(
            np.array(self.population), 
            dist_matrix
        )
        
        # 更新本岛最优
        best_idx = np.argmax(self.fitnesses)
        if 1.0 / self.fitnesses[best_idx] < self.best_distance:
            self.best_distance = 1.0 / self.fitnesses[best_idx]
            self.best_route = self.population[best_idx].copy()
        
        # 遗传操作
        self._create_next_generation(dist_matrix)
        self.generation += 1
    
    def _create_next_generation(self, dist_matrix: np.ndarray):
        """创建下一代"""
        elite_size = max(1, int(self.config.sub_pop_size * self.config.elite_ratio))
        elite_indices = np.argsort(self.fitnesses)[-elite_size:]
        next_pop = [self.population[i].copy() for i in elite_indices]
        
        while len(next_pop) < self.config.sub_pop_size:
            p1 = select_parent(self.population, self.fitnesses, self.config.selection)
            p2 = select_parent(self.population, self.fitnesses, self.config.selection)
            child = crossover(p1, p2, self.config.crossover)
            child = mutate(child, self.config.mutation_rate, self.config.mutation)
            next_pop.append(child)
        
        self.population = next_pop
    
    def get_emigrants(self, num: int = 1) -> List[List[int]]:
        """选择迁出的个体（最优）"""
        best_indices = np.argsort(self.fitnesses)[-num:]
        return [self.population[i].copy() for i in best_indices]
    
    def accept_immigrants(self, immigrants: List[List[int]], dist_matrix: np.ndarray):
        """接受移民，替换最差个体"""
        if not immigrants:
            return
        
        # 评估移民适应度
        immigrant_fitnesses = [
            1.0 / route_distance(imm, dist_matrix) 
            for imm in immigrants
        ]
        
        # 替换最差个体
        worst_indices = np.argsort(self.fitnesses)[:len(immigrants)]
        for idx, (imm, fit) in enumerate(zip(immigrants, immigrant_fitnesses)):
            self.population[worst_indices[idx]] = imm
            self.fitnesses[worst_indices[idx]] = fit
```

### 5.2 岛模型管理器

```python
class IslandModelGA:
    """
    岛模型并行GA管理器，协调多个岛的进化。
    """
    
    def __init__(self, config: IslandModelConfig):
        self.config = config
        self.islands: List[Island] = []
        self.global_best_route = None
        self.global_best_distance = float('inf')
        self.history = []
        
    def initialize(self, dist_matrix: np.ndarray):
        """初始化所有岛"""
        for i in range(self.config.num_islands):
            island = Island(i, self.config.island_config)
            island.initialize(dist_matrix)
            self.islands.append(island)
    
    def run(self, dist_matrix: np.ndarray, generations: int) -> GAResult:
        """运行岛模型GA"""
        self.initialize(dist_matrix)
        
        for gen in range(generations):
            # 每个岛进化一代
            for island in self.islands:
                island.evolve_one_generation(dist_matrix)
            
            # 更新全局最优
            self._update_global_best()
            self.history.append(self.global_best_distance)
            
            # 迁移（按间隔）
            if gen > 0 and gen % self.config.migration_interval == 0:
                self._migrate(dist_matrix)
        
        return GAResult(
            history=self.history,
            best_route=self.global_best_route,
            best_distance=self.global_best_distance
        )
    
    def _migrate(self, dist_matrix: np.ndarray):
        """执行迁移（环状拓扑）"""
        n = len(self.islands)
        
        # 收集所有迁出个体
        emigrants = []
        for island in self.islands:
            emigrants.append(island.get_emigrants(self.config.migration_size))
        
        # 环状迁移：岛i接收来自岛(i-1)的个体
        for i, island in enumerate(self.islands):
            source_idx = (i - 1) % n  # 前一个岛
            island.accept_immigrants(
                emigrants[source_idx], 
                dist_matrix
            )
    
    def _update_global_best(self):
        """更新全局最优解"""
        for island in self.islands:
            if island.best_distance < self.global_best_distance:
                self.global_best_distance = island.best_distance
                self.global_best_route = island.best_route.copy()
```

## 6. 配置参数

```python
@dataclass
class IslandConfig:
    """单个岛的配置"""
    sub_pop_size: int = 25          # 子种群大小
    mutation_rate: float = 0.05
    elite_ratio: float = 0.1
    selection: str = "tournament"
    crossover: str = "ox"
    mutation: str = "swap"
    initializer: str = "random"

@dataclass
class IslandModelConfig:
    """岛模型整体配置"""
    num_islands: int = 4            # 岛数量
    island_config: IslandConfig = None
    migration_interval: int = 10    # 迁移间隔（代）
    migration_size: int = 1         # 每次迁移个体数
    topology: str = "ring"          # 拓扑结构
```

## 7. 复杂度分析

| 指标 | 串行GA | 岛模型GA | 说明 |
|------|--------|---------|------|
| 每代计算量 | O(P×N²) | O(P×N²) | 总种群相同 |
| 每代时间 | T | T/N + O(M×N) | N=岛数，M=迁移量 |
| 通信开销 | 0 | O(G×M×N/I) | I=迁移间隔 |
| 内存使用 | O(P×N) | O(P×N) | 相同 |

## 8. 适用场景

岛模型最适合：
- **大规模并行**：多核、多机环境
- **复杂搜索空间**：需要维持种群多样性
- **通信受限环境**：迁移频率可控
- **超线性加速需求**：通过迁移引入新基因
