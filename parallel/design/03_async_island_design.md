# 异步岛模型（Asynchronous Island Model）并行遗传算法设计文档

## 1. 算法原理

### 1.1 模型概述
异步岛模型是岛模型的改进版本，消除了同步屏障（Barrier），允许各岛以不同速度独立进化。当某个岛完成一代进化后，立即检查是否有来自其他岛的移民，无需等待其他岛。

### 1.2 核心改进
与传统同步岛模型相比：
- **无全局同步**：各岛独立运行，无需等待
- **非阻塞通信**：发送/接收移民不阻塞进化
- **自适应迁移**：根据网络状况动态调整
- **容错性**：单个岛故障不影响其他岛

### 1.3 异步优势
1. **负载均衡**：快速岛可以更多次进化，充分利用计算资源
2. **减少空闲**：消除同步等待时间
3. **灵活性**：适应异构计算环境
4. **扩展性**：更适合大规模分布式系统

### 1.4 数据流程图

```
同步岛模型（有屏障）：                    异步岛模型（无屏障）：

┌─────────────────────────────────┐      ┌─────────────────────────────────┐
│  Generation t                   │      │  Time →                         │
│  ┌─────┐ ┌─────┐ ┌─────┐       │      │                                 │
│  │Isl 0│ │Isl 1│ │Isl 2│       │      │  Island 0: ████████░░░░░░░░░░░ │
│  │ Ev  │ │ Ev  │ │ Ev  │       │      │            Evolve  Migrate     │
│  └──┬──┘ └──┬──┘ └──┬──┘       │      │                                 │
│     │       │       │           │      │  Island 1: ████░░████░░████░░ │
│     ▼       ▼       ▼           │      │            Fast, more gens     │
│  ═════════BARRIER═════════      │      │                                 │
│     │       │       │           │      │  Island 2: ██████░░░░████░░░░ │
│     ▼       ▼       ▼           │      │            Slow, fewer gens    │
│  ┌─────┐ ┌─────┐ ┌─────┐       │      │                                 │
│  │Migr │ │Migr │ │Migr │       │      │  Migration: 非阻塞，随时发生    │
│  └─────┘ └─────┘ └─────┘       │      │                                 │
└─────────────────────────────────┘      └─────────────────────────────────┘

图例：█=计算  ░=空闲/通信
```

## 2. 异步通信机制

### 2.1 非阻塞通信模型
```
┌─────────────────────────────────────────────────────────────────┐
│                     异步通信架构                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   ┌──────────┐         ┌──────────────┐         ┌──────────┐   │
│   │ Island 0 │<───────>│  Message     │<───────>│ Island 1 │   │
│   │          │  Send   │  Queue       │  Receive│          │   │
│   │  ┌────┐  │────────>│  (Async)     │<────────│  ┌────┐  │   │
│   │  │Send│  │         │              │         │  │Recv│  │   │
│   │  │Thread│ │         │  ┌────────┐  │         │  │Thread│ │   │
│   │  └──┬───┘ │         │  │ Buffer │  │         │  └──┬───┘ │   │
│   │     │     │         │  │ Queue  │  │         │     │     │   │
│   │  ┌──▼───┐ │         │  └────────┘  │         │  ┌──▼───┐ │   │
│   │  │Evolve│ │         │              │         │  │Evolve│ │   │
│   │  │Thread│ │         │  ┌────────┐  │         │  │Thread│ │   │
│   │  └──┬───┘ │         │  │ Buffer │  │         │  └──┬───┘ │   │
│   │     │     │         │  │ Queue  │  │         │     │     │   │
│   │  ┌──▼───┐ │         │  └────────┘  │         │  ┌──▼───┐ │   │
│   │  │Recv  │ │         │              │         │  │Send  │ │   │
│   │  │Thread│ │<────────│              │────────>│  │Thread│ │   │
│   │  └──────┘ │  Receive│              │  Send   │  └──────┘ │   │
│   └──────────┘         └──────────────┘         └──────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 消息队列设计
每个岛维护两个队列：
- **Outbox（发件箱）**：待发送的移民
- **Inbox（收件箱）**：接收到的移民

```python
class AsyncIsland:
    def __init__(self, island_id):
        self.id = island_id
        self.outbox = Queue()  # 待发送
        self.inbox = Queue()   # 已接收
        self.lock = Lock()
```

### 2.3 通信协议
```
消息格式：
┌─────────────┬─────────────┬─────────────┬─────────────┐
│  Source ID  │  Timestamp  │  Individual │  Fitness    │
│  (4 bytes)  │  (8 bytes)  │  (N bytes)  │  (8 bytes)  │
└─────────────┴─────────────┴─────────────┴─────────────┘

通信流程：
1. 发送方将移民放入outbox
2. 后台线程异步发送
3. 接收方后台线程接收并存入inbox
4. 进化线程定期检查inbox
```

## 3. 异步迁移策略

### 3.1 触发条件
迁移可以在以下情况触发：
- **时间触发**：每完成一定计算时间
- **代数触发**：每完成一定代数
- **事件触发**：发现新的最优解
- **请求触发**：收到其他岛的移民请求

本项目采用**时间触发+事件触发**的混合策略。

### 3.2 自适应迁移率
```python
def adaptive_migration_interval(island):
    """
    根据种群多样性动态调整迁移间隔。
    多样性高时减少迁移，多样性低时增加迁移。
    """
    diversity = calculate_diversity(island.population)
    
    if diversity < 0.3:  # 多样性低
        return max(5, island.config.migration_interval // 2)
    elif diversity > 0.7:  # 多样性高
        return island.config.migration_interval * 2
    else:
        return island.config.migration_interval
```

### 3.3 选择性迁移
只迁移"有价值"的个体：
- 本岛最优解优于上次迁移时的解
- 个体适应度高于阈值
- 与上次迁移的个体有足够差异

## 4. 伪代码实现

### 4.1 异步岛类

```python
import threading
from queue import Queue
from concurrent.futures import ThreadPoolExecutor

class AsyncIsland:
    """
    异步岛模型中的单个岛。
    包含独立的进化线程和通信线程。
    """
    
    def __init__(self, island_id: int, config: AsyncIslandConfig):
        self.id = island_id
        self.config = config
        
        # 种群数据
        self.population = []
        self.fitnesses = []
        self.best_route = None
        self.best_distance = float('inf')
        self.generation = 0
        
        # 通信队列
        self.inbox = Queue()      # 接收其他岛的移民
        self.outbox = Queue()     # 待发送的移民
        self.neighbors = []       # 邻居岛列表
        
        # 线程控制
        self.running = False
        self.evolve_thread = None
        self.send_thread = None
        self.receive_thread = None
        
        # 同步原语
        self.pop_lock = threading.Lock()
        self.stats_lock = threading.Lock()
        
    def start(self, dist_matrix: np.ndarray):
        """启动岛的各个线程"""
        self.running = True
        self.initialize(dist_matrix)
        
        # 启动进化线程
        self.evolve_thread = threading.Thread(
            target=self._evolve_loop, 
            args=(dist_matrix,)
        )
        self.evolve_thread.start()
        
        # 启动通信线程
        self.send_thread = threading.Thread(target=self._send_loop)
        self.send_thread.start()
        self.receive_thread = threading.Thread(target=self._receive_loop)
        self.receive_thread.start()
    
    def stop(self):
        """停止所有线程"""
        self.running = False
        if self.evolve_thread:
            self.evolve_thread.join()
        if self.send_thread:
            self.send_thread.join()
        if self.receive_thread:
            self.receive_thread.join()
    
    def _evolve_loop(self, dist_matrix: np.ndarray):
        """进化循环（主线程）"""
        last_migration_gen = 0
        
        while self.running:
            # 进化一代
            with self.pop_lock:
                self._evolve_one_generation(dist_matrix)
            
            # 检查是否需要迁移
            interval = self.config.migration_interval
            if self.generation - last_migration_gen >= interval:
                self._prepare_emigrants()
                last_migration_gen = self.generation
            
            # 处理接收到的移民
            self._process_immigrants(dist_matrix)
            
            self.generation += 1
    
    def _evolve_one_generation(self, dist_matrix: np.ndarray):
        """进化一代（需持有pop_lock）"""
        # 评估适应度
        self.fitnesses = parallel_evaluate_fitness(
            np.array(self.population), 
            dist_matrix
        )
        
        # 更新最优
        best_idx = np.argmax(self.fitnesses)
        current_best_dist = 1.0 / self.fitnesses[best_idx]
        
        with self.stats_lock:
            if current_best_dist < self.best_distance:
                self.best_distance = current_best_dist
                self.best_route = self.population[best_idx].copy()
        
        # 遗传操作
        self._create_next_generation()
    
    def _prepare_emigrants(self):
        """准备迁出个体"""
        with self.pop_lock:
            # 选择最优个体
            best_indices = np.argsort(self.fitnesses)[-self.config.migration_size:]
            emigrants = [self.population[i].copy() for i in best_indices]
            emigrant_fitnesses = [self.fitnesses[i] for i in best_indices]
        
        # 放入发件箱
        for imm, fit in zip(emigrants, emigrant_fitnesses):
            self.outbox.put({
                'source': self.id,
                'individual': imm,
                'fitness': fit,
                'timestamp': time.time()
            })
    
    def _process_immigrants(self, dist_matrix: np.ndarray):
        """处理接收到的移民"""
        immigrants = []
        
        # 非阻塞获取所有可用移民
        while not self.inbox.empty():
            try:
                msg = self.inbox.get_nowait()
                immigrants.append(msg)
            except:
                break
        
        if not immigrants:
            return
        
        with self.pop_lock:
            # 评估移民
            immigrant_routes = [msg['individual'] for msg in immigrants]
            immigrant_fits = [
                1.0 / route_distance(r, dist_matrix) 
                for r in immigrant_routes
            ]
            
            # 替换最差个体
            num_to_replace = min(len(immigrants), len(self.population) // 4)
            worst_indices = np.argsort(self.fitnesses)[:num_to_replace]
            
            for i, idx in enumerate(worst_indices):
                if i < len(immigrant_routes):
                    self.population[idx] = immigrant_routes[i]
                    self.fitnesses[idx] = immigrant_fits[i]
    
    def _send_loop(self):
        """发送循环（后台线程）"""
        while self.running:
            try:
                # 等待待发送消息
                msg = self.outbox.get(timeout=0.1)
                
                # 发送给所有邻居
                for neighbor in self.neighbors:
                    neighbor.inbox.put(msg)
                    
            except:
                continue
    
    def _receive_loop(self):
        """接收循环（后台线程）- 实际工作由inbox队列处理"""
        # 在单机上，接收由_send_loop直接完成
        # 分布式环境下，这里处理网络接收
        pass
```

### 4.2 异步岛模型管理器

```python
class AsyncIslandModelGA:
    """
    异步岛模型并行GA管理器。
    """
    
    def __init__(self, config: AsyncIslandModelConfig):
        self.config = config
        self.islands: List[AsyncIsland] = []
        self.global_best_route = None
        self.global_best_distance = float('inf')
        self.history = []
        self.start_time = None
        
    def initialize(self, dist_matrix: np.ndarray):
        """初始化所有岛"""
        # 创建岛
        for i in range(self.config.num_islands):
            island = AsyncIsland(i, self.config.island_config)
            self.islands.append(island)
        
        # 设置邻居（环状拓扑）
        n = len(self.islands)
        for i, island in enumerate(self.islands):
            island.neighbors = [
                self.islands[(i - 1) % n],  # 左邻居
                self.islands[(i + 1) % n]   # 右邻居
            ]
    
    def run(self, dist_matrix: np.ndarray, max_time: float = None, 
            max_generations: int = None) -> GAResult:
        """
        运行异步岛模型GA。
        
        停止条件：
        - max_time: 最大运行时间（秒）
        - max_generations: 所有岛的总代数
        """
        self.initialize(dist_matrix)
        self.start_time = time.time()
        
        # 启动所有岛
        for island in self.islands:
            island.start(dist_matrix)
        
        # 监控循环
        try:
            while True:
                time.sleep(0.1)  # 减少CPU占用
                
                # 更新全局最优
                self._update_global_best()
                
                # 记录历史
                self.history.append(self.global_best_distance)
                
                # 检查停止条件
                if max_time and (time.time() - self.start_time) >= max_time:
                    break
                    
                if max_generations:
                    total_gens = sum(isl.generation for isl in self.islands)
                    if total_gens >= max_generations:
                        break
                        
        except KeyboardInterrupt:
            pass
        finally:
            # 停止所有岛
            for island in self.islands:
                island.stop()
        
        return GAResult(
            history=self.history,
            best_route=self.global_best_route,
            best_distance=self.global_best_distance
        )
    
    def _update_global_best(self):
        """更新全局最优解"""
        for island in self.islands:
            with island.stats_lock:
                if island.best_distance < self.global_best_distance:
                    self.global_best_distance = island.best_distance
                    self.global_best_route = island.best_route.copy()
```

## 5. 性能优化策略

### 5.1 减少锁竞争
```python
# 优化前：频繁加锁
with self.pop_lock:
    for i in range(len(self.population)):
        self.population[i] = mutate(...)

# 优化后：批量处理
new_population = []
for i in range(len(self.population)):
    new_population.append(mutate(...))
with self.pop_lock:
    self.population = new_population
```

### 5.2 批量通信
```python
def _send_loop_optimized(self):
    """批量发送优化"""
    batch = []
    while self.running:
        try:
            msg = self.outbox.get(timeout=0.01)
            batch.append(msg)
            
            # 批量发送
            if len(batch) >= 5:
                for neighbor in self.neighbors:
                    for msg in batch:
                        neighbor.inbox.put(msg)
                batch = []
        except:
            # 发送剩余消息
            if batch:
                for neighbor in self.neighbors:
                    for msg in batch:
                        neighbor.inbox.put(msg)
                batch = []
```

## 6. 复杂度分析

| 指标 | 同步岛模型 | 异步岛模型 | 改进 |
|------|-----------|-----------|------|
| 同步开销 | O(G×N) | 0 | 消除屏障 |
| 空闲等待 | 有 | 无 | 完全利用 |
| 通信延迟敏感度 | 高 | 低 | 更鲁棒 |
| 实现复杂度 | 中 | 高 | 需要锁管理 |
| 适用环境 | 同构集群 | 异构/广域网 | 更广泛 |

## 7. 适用场景

异步岛模型最适合：
- **异构计算环境**：不同计算能力的节点
- **广域网环境**：网络延迟不稳定
- **容错需求**：部分节点可能失效
- **动态负载**：运行时负载变化
