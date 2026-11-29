# DeepInfer EPLB：MoE 负载均衡与专家权重重排

---

## 1. 从一个问题开始：为什么热门专家会拖垮整群卡

我们先把场景摆清楚。MoE 模型里，每个 token 经 router 选出 top-k 个**逻辑专家**（logical expert，模型定义里的抽象专家）。部署到多卡上时，只有真正带一份权重、占着显存的实体才叫**物理专家**（physical expert）。没有冗余时，两者一一对应；有冗余时，一个热门逻辑专家会有多个物理副本，推理时这些副本平分该专家分到的 token。

专家并行（EP）把物理专家切到各 rank：token 先经 all-to-all 发到目标专家所在的卡，算完再发回来。这里藏着一个残酷的事实——**EP 下所有卡齐步走，最忙的那张卡决定整层耗时，其余卡都在等它**。而 router 的选择是数据相关的，现实中专家热度接近 Zipf 分布，少数专家会吃掉远超平均的 token。于是平均 GPU 利用率看着不低，尾延迟却被单点拖垮。

```mermaid
flowchart LR
    T[Token 批次] --> R[Router]
    R -->|top-k 选择| E0[逻辑专家 0\n热门]
    R -->|top-k 选择| E1[逻辑专家 1]
    R -->|top-k 选择| E2[逻辑专家 2\n冷门]
    E0 -->|all-to-all| P0[物理专家 0]
    E0 -->|all-to-all| P0b[物理专家 0 副本]
    E1 -->|all-to-all| P1[物理专家 1]
    E2 -->|all-to-all| P2[物理专家 2]
    P0 --> B1[Rank 0 很忙]
    P0b --> B2[Rank 1 很忙]
    P1 --> B3[Rank 2 空闲]
    P2 --> B4[Rank 3 空闲]
    B1 --> W[整层耗时 = 最忙 rank]
    B2 --> W
    B3 --> W
    B4 --> W
```

DeepInfer 的 EPLB（Expert Parallel Load Balancing）用两级手段化解它：

1. **复制**：给热门逻辑专家多开副本，把它的负载摊薄（对应 `policy.py` 前半）；
2. **重排（装箱）**：把热副本与冷副本混搭到各 rank，让每张卡的峰值尽量低（对应 `policy.py` 后半 + `shuffle.py`）。

在展开算法之前，先记住三个数量关系，它们贯穿全文：

- `num_physical = num_logical + num_redundant`，即物理槽位总数 = 逻辑专家数 + 冗余副本数；
- `total_num_experts = ep_size × num_local_physical_experts`，因此 `num_logical + num_redundant` 必须能被 `ep_size` 整除（DeepInfer 的配置逻辑会把冗余下限向上取整到满足整除的值）；
- 记 `capacity = num_local_physical_experts`（每个 rank 放几个物理专家），则 `num_ranks = num_physical // capacity`。

一句话直觉：**物理专家总数是一块固定大小的"地皮"，EPLB 要决定哪几块地给哪个逻辑专家，以及这些地怎么分到各 rank。**

---

## 2. 三张映射表：后面一切操作都围着它们转

把物理槽位编号 `0 … num_physical-1` 想成"工位"，每轮规划就是给工位发牌子。三张表如下：

| 表 | 形状 | 含义 | 主要用途 |
|---|---|---|---|
| `physical_to_logical_map` | `[num_layers, num_physical]` | 每个物理槽位上放的是哪个逻辑专家 | 按槽位遍历：排布、搬运 |
| `logical_to_physical_map` | `[num_layers, num_logical, num_redundant+1]` | 每个逻辑专家的副本槽位列表，无效位填 `-1` | 按专家查副本：分配冗余、查 senders |
| `logical_count` | `[num_layers, num_logical]` | 该逻辑专家当前有几个副本 | 计算每副本负载 |

这三张表互相冗余，但冗余的程度并不对称。`physical_to_logical_map` 与 `logical_to_physical_map` 确实**互为反查**——知道一张就能推出另一张；而 `logical_count` 只是由映射表**派生出的副本计数**，它能由另外两张表统计得到，反过来却无法凭一个计数还原出具体槽位分配。代码里正是利用这个不对称：`physical_to_logical_map` 方便"按槽位遍历"，`logical_to_physical_map` 方便"按专家查副本"，`logical_count` 只负责回答"这个专家现在有几份"。读者可以把前两张表想成数据库里互为反查的两个索引——冗余不是浪费，而是让不同视角的访问都变成 O(1)；第三张则是索引上派生出的统计列。

```mermaid
flowchart TB
    subgraph L["逻辑专家视角：logical_to_physical_map / logical_count"]
        L0["逻辑专家 0<br/>count = 2"]
        L1["逻辑专家 1<br/>count = 1"]
    end
    subgraph P["物理槽位视角：physical_to_logical_map"]
        S0["槽位 0"]
        S1["槽位 1"]
        S2["槽位 2"]
    end
    L0 --> S0
    L0 --> S2
    L1 --> S1
    S0 -.->|"反查"| L0
    S1 -.->|"反查"| L1
    S2 -.->|"反查"| L0
```

另外两个输入会在后面反复出现：`tokens_per_expert`（形状 `[num_steps, num_moe_layers, num_logical]`，最近 N 步每个逻辑专家收到的 token 数，是负载预测的原始信号）和 `capacity`（排布阶段的容量约束）。

---

## 3. 冗余副本分配：反复劈开最重的那一块

入口函数 `rebalance_experts_global` 做的事分两步：**先定副本数（谁该多几份），再定位置（这些副本放哪张卡）**。本节讲前半，即"谁该多几份"。

### 3.1 先把地皮划好

初始化时，`physical_to_logical_map` 用 `torch.empty` 创建——前 `num_logical` 个槽位依次填 `0, 1, …, num_logical-1`，后 `num_redundant` 个槽位暂未初始化（语义上是"待分配"，字面并非 `-1` 占位），随即由接下来的循环逐个填满；对应地 `logical_to_physical_map[:, :, 0] = arange(num_logical)`，`logical_count` 全置 1。直觉上，每个逻辑专家先有一份"原配"工位，剩下的是待分配的"加座"。

### 3.2 目标函数：为什么是"每步每副本负载"峰值之和

先给直觉版，再给精确版。直觉上我们要压制的是"每副本负载"的最大值：

$$\min \quad \max_{e}\ \frac{\text{tokens}_e}{\text{count}_e}$$

为什么要除以 $\text{count}_e$？因为加了副本后，该专家的负载会被副本平分；真正决定卡上耗时的是**单个物理专家**上的负载，而不是逻辑专家的总负载。如果只看 $\max_e \text{tokens}_e$，会永远去复制本来就已经最热的专家、却忽略它复制一次后可能已经不再是瓶颈。

但代码保留的是历史 **N 个 step** 的负载（`tokens_per_expert` 形状 `[num_steps, num_moe_layers, num_logical]`），而不是把它们先加总。于是精确目标是"每个历史步的每副本峰值，再对步求和"——与第 4 节物理排布的"每步最忙 rank 之和"是同一个口径：

$$\min \quad \sum_{s=1}^{\text{num\_steps}}\ \max_{e}\ \frac{\text{tokens}_{s,e}}{\text{count}_e}$$

注意这两个式子并不等价：$\max_e$ 与 $\sum_s$ 不能交换。讲义先给出直觉版是为了突出"除以 count"这个要点，请以后一式为准。为此定义两个量（都沿 step 维保留，下标 $s$ 表示 step、$e$ 表示专家）：

$$\text{score}_{s,e} = \frac{\text{tokens}_{s,e}}{\text{logical\_count}_e},\qquad \text{score\_added}_{s,e} = \frac{\text{tokens}_{s,e}}{\text{logical\_count}_e+1}$$

前者是"当前各专家各步的每副本负载"，后者是"若这一轮复制 e，e 在各步的新每副本负载"。

### 3.3 两次 max、一次 scatter：把"试遍候选"压进张量运算

朴素做法是对每个候选专家 e 都建一张新表、算一遍新目标值，代价 O(num_logical²)。代码里的写法把它压成了几次张量运算。先把目标写成可直接计算的形式：对候选 e，

$$\text{cost}[l, e] \;=\; \sum_{s}\ \max\Big(\underbrace{\max_{e'\neq e}\text{score}_{s,l,e'}}_{\text{其余专家的峰值}},\ \text{score\_added}_{s,l,e}\Big)$$

即"复制 e 之后，e 自己的每副本负载变成 `score_added`，其余专家不变，逐 step 取峰值再求和"，选 $e^* = \arg\min_e \text{cost}$。关键是第一项"去掉 e 之后的峰值"怎么便宜地得到。技巧是：

1. `values, indices = score.max(-1)`，沿 expert 维取最热点，形状 `[steps, layers]`（`values` 即当前峰值，`indices` 是每步每层最热的专家号）；
2. 以 `indices` 为"当前唯一可能决定峰值的位置"：把 `score_added` 在 `indices` 处 gather 出来，用 `scatter_` 回填进 `score` 的一份拷贝——得到"把 `indices` 所指专家换成 `score_added` 后的 score"；
3. 对这份被改过的 score 再取一次 `max(-1)` 并沿 step 求和，形状 `[layers, logical]`——这就是**把 `indices` 专家复制一次之后**的目标值；
4. `argmin(-1)` 沿 expert 维取最小，即本轮该复制的专家 j。

**这里有一个必须说清的语义细节**：第 1 步的 `indices` 是每个 `(step, layer)` 各自的最热专家，不同 step 可能不同。所以严格地说，第 3 步算出的并不是"固定复制同一个 e"的 `cost`，而是"每个 step 各自复制其最热专家"的一个下界式估计；代码再用 `values.sum(0)` 之类的量做一次修正，使 `argmin` 落在 expert 维上并选出 j。换句话说，这是一次**带近似的贪心扫描**，而非对全部候选 e 的精确重算——它的成立条件是"峰值几乎总由同一个最热专家决定"（热门专家集中时确实如此），代价是极端同分场景下可能选到次优 j，但不破坏"优先复制最热专家"的方向。读代码时不必纠结这一步的精确性，抓住"用两次 max + 一次 scatter 把 O(num_logical²) 降成几次张量运算"这个意图即可。

```mermaid
flowchart LR
    A["score[s,l,e]\n= tokens / count"] --> B["score.max(-1)\n→ values, indices[s,l]"]
    B --> C["scatter_: 在 indices 处\n回填 score_added"]
    C --> D["再 max(-1) 并 sum(step)\n→ [layers, logical]"]
    D --> E["argmin(-1)\n→ 本轮复制对象 j"]
    E -->|"更新三张表"| A
```

如此循环 `num_redundant` 轮，每轮复杂度 O(num_layers × num_logical × num_steps)，全程张量化、一次处理所有 layer。每轮选定 j 后更新三张表：新槽位 `physical_index = num_logical + i`，依次写入 `physical_to_logical_map[:, physical_index] = j`、`logical_to_physical_map[j, logical_count] = physical_index`、`logical_count[j] += 1`。

> **算法视角**：这套"反复劈开当前最重那块"的规则，是 3.2 节目标 $\sum_s \max_e \text{score}_{s,e}$ 的贪心近似，等价于带基数约束的 makespan 调度启发式。它**不保证全局最优**，但极快、实践中足够好；3.3 的近似扫描又在其上叠了一层近似，两者都不影响"热门专家优先获得副本"这个主方向。

### 3.4 一个让选择确定性的小扰动

代码里有一行容易被忽略：`tokens_per_expert_all_diff = tokens_per_expert + arange_logical * 1e-4`。

它给逻辑专家维度加了一个递增的微小偏置，目的是让 `score` 各元素几乎必然互不相同。为什么在意这个？因为当两个专家负载真·同分时，`max` / `argmin` 的返回在理论上行为不确定，可能这次选 3 号、下次选 7 号，破坏可复现性。加了偏置后，同分时偏向由偏置方向决定，**确定性被钉死**。

这里要把**两个阶段的平局规则分开看**，它们不是同一条规则：

- **副本分配阶段（本节）**：偏置 `arange_logical * 1e-4` 加在 expert 维上，编号大的专家 `score` 略大，`max(-1)` 优先选它——同分时偏向**编号大**的一方。副作用几乎可忽略：只有两个专家的 `score`（注意是 `tokens/count`，换算成 token 差距即 `1e-4 × count`）差距小于 1e-4 时，才会因偏置而改变选择。
- **物理排布阶段（第 4 节）**：排序用 `stable=True` 保留原槽位顺序，`argmin` 同分取**最小 rank ID**——同分时偏向**编号小**的一方。

两处方向并不一致，但目标一致：都是把"理论上任意"的同分结果替换成"固定可复现"的结果。读者不要把它们当成同一条规则记，而要理解成"两个阶段各自钉死自己的平局"。

至于 `score` 用扰动、`score_added` 用原始 `tokens` 这个细微不对称，也值得说一句：它不影响"优先复制最热专家"的贪心方向，作用是让 `values` 在非 argmax 位置保持严格相等，从而把偏置的效力集中到"决定谁是 argmax"上。它参与的是平局打破，而非主方向——读代码时知道它是"只为打破平局"即可。

---

## 4. 物理排布：把副本装进 rank，压平每一步的峰值

副本数定好后，进入 `policy.py` 的后半——`_batch_greedy_indices`。它要解决的是装箱问题：把本层所有物理专家分到 `num_ranks` 个 rank、每 rank 恰好 `capacity` 个。

### 4.1 目标为什么是"每一步最忙 rank 之和"

注释里写得很清楚，逐 layer 独立地最小化：

$$\min\ \sum_{i=1}^{\text{num\_steps}}\ \max_{j=1}^{\text{num\_ranks}} \big(\text{rank } j \text{ 在 step } i \text{ 的负载}\big)$$

换成大白话：让"每个历史步中最忙 rank 的负载"之和尽量小。这是 **min-max（makespan）视角**，而不是"让总量平均"。为什么不能只求总量平均？因为总量平均可能让某一步的所有热点恰好挤在一张卡上——那一步的尾延迟就爆了，而这正是推理最怕的。

### 4.2 输入准备：先按总负载降序排

三个输入先备好（注意形状从 `[layers, num_logical]` 到 `[layers, num_physical]` 的那一跳）：

- 先算**逻辑维**的每副本负载：`tokens_per_expert.sum(0) / logical_count`，形状 `[layers, num_logical]`；
- 再用 `physical_to_logical_map` 把这份逻辑维负载 **gather 到物理维**，得到 `weights`，形状 `[layers, num_physical]`——每个物理槽位的历史总负载（副本已平分）。这一步不可省：冗余分配之后多个物理槽位指向同一逻辑专家，必须"按槽位查它属于哪个逻辑专家、再取该逻辑专家的负载"，形状才对得上；
- `physical_order`：按 `weights` **降序**排列的物理槽位，形状 `[layers, num_physical]`，用 `stable=True` 保证同负载时保留原槽位顺序（又一次钉死确定性）；
- `vectors`：同样是"换轴 + 除 count + gather 到物理维"，`tokens_per_expert` 换轴为 `[layers, num_logical, steps]`、除以 `logical_count` 得每副本每步负载，再经 `physical_to_logical_map` gather 成 `[layers, num_physical, steps]`。取 `expert_order = physical_to_logical_map.gather(physical_order)`，就得到降序序列上每个位置对应的逻辑专家，供主循环取 vector。

一句话：`weights` / `vectors` 是**物理槽位**视角的量，必须由逻辑维经映射表 gather 而来——跳过这一步，后面按 `physical_order` 排序就无从对齐。

**为什么要先按总负载降序？** 因为贪心对"大件"先放更稳：热门副本先挑位置，冷门副本后填缝。这是 LPT（Longest Processing Time first）的经典思路，直觉上就像搬家时先放大衣柜、再用小箱子塞缝，比反过来更不容易卡住。

### 4.3 主循环：三样状态，一个 argmin

整个贪心过程只维护三样状态：

| 张量 | 形状 | 含义 |
|---|---|---|
| `loads` | `[layers, ranks, steps]` | 各 rank 各 step 已累计负载 |
| `peaks` | `[layers, steps]` | 当前各 step 的 rank 最大负载 |
| `occupancy` | `[layers, ranks]` | 各 rank 已放几个专家 |

按 `expert_order` 顺序，逐个放置专家（共 `num_physical` 轮）。每一轮的核心只有一行值得记住：

```text
candidates = max(loads + vector, peaks)
```

解释一下：把当前 expert 放到 rank j 后，step i 的新"最忙 rank 负载"是什么？是 `max(旧 peaks_i, loads_{j,i} + vector_i)`——要么这个 rank 没超过原来的峰值，要么它顶替成为新的峰值。对所有 rank 算出这个 `candidates` 后，`scores = candidates.sum(-1)` 就是"若放这里，目标函数的取值"，`argmin` 给出本轮该放的 rank。已满的 rank 用 `masked_fill_(occupancy == capacity, inf)` 排除，同分时 `argmin` 取最小 rank ID（确定性，又一处）。

```mermaid
flowchart TB
    Start["按总负载降序排好 physical_order"] --> Loop{"还有专家没放？"}
    Loop -->|"是"| Cand["candidates = max(loads + vector, peaks)"]
    Cand --> Mask["已满 rank 置 inf"]
    Mask --> Argmin["argmin → 目标 rank"]
    Argmin --> Upd["更新 loads / peaks / occupancy / indices"]
    Upd --> Loop
    Loop -->|"否"| Done["输出 indices：\n每 capacity 个为一组 = 一个 rank"]
```

放定之后更新四件事：`indices[layer, rank*capacity + occupied] = physical_order[layer, job_index]`、`occupancy += 1`、`loads[layer, rank] += vector`、`peaks = max(peaks, updated)`。

有两个工程细节值得停下来看一眼。第一，**循环次数与层数无关**——每一轮都在所有 layer 上并行做完，循环只等于每层的物理专家数，这是张量化的威力。第二，代码用 `torch.add(..., out=candidates)`、`torch.maximum(..., out=...)` 这类"带 out 参数、原地写进预分配缓冲"的写法，避免每轮新建张量，省掉显存分配的开销。

### 4.4 结果长什么样

返回的 `indices` 形状 `[num_layers, num_physical]`，每层是原物理槽位编号的一个排列；**每连续 `capacity` 个元素表示一个 rank 放置的物理专家**。它是"旧槽位的一个重排方案"，接下来就要靠它把权重真正搬过去。

---

## 5. 逆映射：从"新位置放谁"到"旧位置去了哪"

排布之前，`logical_to_physical_map` 里记的是**旧槽位号**。排布之后，旧槽位 x 的内容搬到了新槽位 `new_slot(x)`。要更新这张表，就得回答反过来的问题——"旧槽位 x 现在在哪？"这在数学上就是求 `indices` 的逆排列。

技巧很简单：`indices` 是一个排列，`indices.argsort(-1)` 就是它的逆，满足 `inv[indices[k]] = k`。拿到逆表后，把整张 `logical_to_physical_map` 当成一个长向量，一次性查表替换：

```text
flat     = logical_to_physical_map.view(num_moe_layers, -1)
new_flat = inv.gather(-1, flat)
```

有一个坑要绕开：无效位 `-1` 不能直接拿去 gather（会绕到最后一位甚至越界）。做法是**先保存原始掩码 `mask = (logical_to_physical_map == -1)`，把 `-1` 临时置 0**，做完 gather 后**再用这份保存的 mask 把 `-1` 写回**。关键在于用的是变换前保存的原始 mask，而不是事后反推——因为 0 号槽位本身合法，事后无法从值上区分"本来就是 0"和"由 -1 临时改成的 0"。这个"存 mask、置零、还原"的技巧，在写索引变换代码时几乎总要用到。

```mermaid
flowchart LR
    subgraph Old["旧布局"]
        O0["旧槽位 0"]
        O1["旧槽位 1"]
        O2["旧槽位 2"]
        O3["旧槽位 3"]
    end
    subgraph New["新布局（按 rank 分块）"]
        N0["新槽位 0<br/>Rank0"]
        N1["新槽位 1<br/>Rank0"]
        N2["新槽位 2<br/>Rank1"]
        N3["新槽位 3<br/>Rank1"]
    end
    O1 -->|"indices"| N0
    O3 -->|"indices"| N1
    O0 -->|"indices"| N2
    O2 -->|"indices"| N3
    N0 -.->|"argsort = 逆映射"| O1
    N2 -.->|"argsort = 逆映射"| O0
```

---

## 6. 权重重排：为什么必须原地搬运

到这里，`policy.py` 已经算出一张完美的"布局图纸"。但 GPU 显存里的权重还躺在旧位置，必须物理搬运，否则新映射指向的是错的权重。这就是 `shuffle.py` 的活。

搬运有三个硬约束，理解它们就理解了 `shuffle.py` 的全部设计：

1. **必须原地（inplace）**：显存紧张，不能另开一份完整权重。Decode 阶段权重是显存大头，KV cache 还要抢空间，多一份权重往往直接 OOM；
2. **源不能被覆盖**：如果存在 `(a→b)` 和 `(b→c)` 两条搬运，先写 b 就会把 `a→b` 的源冲掉。解法是"先镜像/缓冲、后写目标"；
3. **通信不能死锁**：P2P 收发双方必须对"谁发给谁、用哪个 buffer"达成一致，否则就是"你等我、我等你"。

DeepInfer 给了两条实现路径，共用同一套规划逻辑，只是"远端数据怎么拿"不同：`expert_model_parallel_shuffle_inplace` 用 NCCL batched P2P 加接收缓冲，可跨节点、通用；`expert_model_parallel_shuffle_inplace_intranode` 用 `symm_mem`/IPC 把对端权重镜像成可直接读的内存，限单机、更快更简单。两者都要求各层 hidden_size 相同——P2P 版逐层复用 `recv_buffers`，IPC 版逐层复用同一块 `mirror`，前提并无差别（详见第 10 节）。我们先讲通用的 P2P 版，再回过来看 intranode 版如何更优雅。

```mermaid
flowchart TB
    Map["policy.py 给出的新三张表"] --> Plan["shuffle 规划阶段"]
    Plan --> Intra["_plan_intra_copies\n卡内可满足的拷贝"]
    Plan --> Remote["_remote_routes\n跨卡收发关系"]
    Remote --> Pair["_paired_sender\n两端同一张配对表"]
    Pair --> Buf["recv_buffers 分桶收发"]
    Buf --> Write["缓冲 → 目标槽位"]
    Intra --> Write
    Write --> Done2["权重就位，映射生效"]
```

---

## 7. 通用 P2P 实现：规划、配对、分桶

### 7.1 整体结构与缓冲复用

逐 layer 调 `_shuffle_layer_p2p`；各层复用同一套 `recv_buffers`。复用之所以成立，前提是各层 hidden_size 相同、缓冲区大小一致。缓冲只在"层内"作中转，层与层之间可覆盖——这也是省显存的关键。

### 7.2 先解决卡内：能本地满足的就不走网络

`_plan_intra_copies` 先处理最便宜的情况：源和目标在同一张卡上。

输入是本卡的 `origin_local` 与 `current_local`（本卡槽位上的旧/新逻辑专家列表）。先标记 `received[i] = (origin_local[i] == current_local[i])`，即槽位 i 原位不变，无需远端数据、也无需拷贝。然后对每个目标槽位 dst，若它需要的逻辑专家在本卡某源槽位 src 上（且 dst 还没被满足），就记一个拷贝对 `(src, dst)`，并把 `received[dst]` 置 True。策略是贪心、先到先得：**每个 dst 只配一个 src，但一个 src 槽位可以满足多个 dst**——当同一 expert 在本卡旧布局占多个槽位、新布局也需要多份时，就会从同一个 src 复制到多个 dst。

这里埋着一个**源覆盖陷阱**，正是第 6 节"源不能被覆盖"那条约束落在本卡上的样子：某个卡内拷贝的 src 槽位，本身可能又是远端接收的目标槽位——如果先写远端目标，src 就变成了新权重，之后再执行卡内拷贝就会把新值复制到别处，静默出错。接收缓冲只保全了"远端收来的数据"，并不保全"本卡里作为拷贝源的旧权重"。所以收尾阶段必须遵守一个顺序：**先做完所有卡内拷贝对（此刻 src 仍是旧权重），再把接收缓冲写回远端接收目标，同一 expert 的其余目标槽位最后从已就位的缓冲复制**。换句话说，卡内拷贝的源是靠"执行顺序"保全的，而不是靠缓冲——这一点在 7.6 与第 10 节还会各点一次。

做完规划这一步，剩下 `received=False` 的槽位，才是真正需要远端数据的——它们进入跨卡路由。

### 7.3 再解决跨卡：谁有、谁要、谁发给谁

`_remote_routes` 对每个需要跨卡搬运的逻辑专家 `expert` 建立收发关系：

- `senders`：所有满足 `origin[i] == expert` 的槽位，按 `(rank, 首个本地槽位)` 记录；**同一 rank 只记一次**（与上一条 rank 不同才追加），并按 rank 升序；
- `wanters`：`current[i] == expert` 的 rank 列表，同样去重、升序；
- `receivers = wanters − senders`：本卡本来就有该专家的 rank 优先本地满足（已在上一小步处理），不再重复收。

去重和排序不是洁癖，而是为下一步的配对协议服务——**收发双方必须对"第 j 个 receiver 由第几个 sender 供给"算出同一个答案**。

### 7.4 配对函数：两端必须算出同一张表

`_paired_sender` 回答的就是那个问题。设 `n = num_receivers // num_senders`：前 `n × num_senders` 个 receiver 均分，每个 sender 连续服务 n 个；余下的（不能整除时）**轮转补齐**。有一个边界值得单独说清：当 `num_receivers < num_senders` 时 `n = 0`，"前 n 个"为空，所有 receiver 都走轮转分支，即第 j 个 receiver 由第 j 个 sender 服务（此时 `num_receivers ≤ num_senders` 自然成立，不会越界）。

```mermaid
flowchart LR
    subgraph Senders["senders（持有该 expert）"]
        S0["Sender 0"]
        S1["Sender 1"]
    end
    subgraph Receivers["receivers（需要该 expert）"]
        R0["Recv 0"]
        R1["Recv 1"]
        R2["Recv 2"]
        R3["Recv 3"]
        R4["Recv 4"]
    end
    S0 -->|"服务前 n 个"| R0
    S0 -->|"服务前 n 个"| R1
    S1 -->|"服务前 n 个"| R2
    S1 -->|"服务前 n 个"| R3
    S0 -->|"轮转补齐"| R4
```

为什么这么较真？因为 P2P 的 `isend` 和 `irecv` 是两端各自发起的，只有两端用**同一个函数、同一套排序规则、各自用本地视角的编号**算出同一张配对表，`isend`/`irecv` 才能一一对应。一旦错位，就是经典的死锁：A 在等 B 收，B 在等 A 发，谁也不动。整个函数存在的意义，就是把"两端达成一致"这件事写成一份双方都遵守的协议。

### 7.5 分桶收发：在并发与死锁风险之间取中

配对好后就可以通信了。代码按 `(rank 差) % DEEPINFER_REARRANGE_P2P_GROUPS` 把 P2P 操作分桶：每桶内构造一批 `dist.P2POp(isend/irecv, ...)`，调 `dist.batch_isend_irecv(ops)`，然后对桶内所有 `req.wait()`。

为什么要分桶，而不是一次性把所有 P2P 全发出去？先看代码的循环结构：**桶与桶之间是串行的**——桶 k 的所有 `req.wait()` 完成，才会处理桶 k+1；并发只发生在桶内。于是 `G = DEEPINFER_REARRANGE_P2P_GROUPS` 是一个"并发 ↔ 安全"的旋钮，但方向与直觉相反：

- `G = 1`：所有 P2P 塞进同一个桶，**最大并发**、搬运最快，但一次性挂起的请求最多，底层资源竞争与乱序风险也最高；
- `G` 越大：每桶操作越少、桶间串行占比越高，**总并发越低**、搬运越慢，但越稳妥。

所以"桶数越大越好"是错的——恰恰相反，桶数越小、每桶越大，并发越高。分桶的主要作用是**控制每批 P2P 的挂起数量**，避免一次性发起过多请求；环形等待（A 等 B、B 等 C、C 等 A）的风险也随之降低，但要注意 `batch_isend_irecv` 本身是非阻塞的，同桶内即便存在依赖环也不一定死锁，"避免环形等待"只是直觉化的近似说法，不是严格机制。最优 `G` 依赖 NVLink/RDMA 拓扑与 EP 大小，需要实测。

```mermaid
sequenceDiagram
    participant A as Rank A
    participant B as Rank B
    participant C as Rank C
    Note over A,C: 桶 k：按 (rank 差) % G 分组
    A->>B: isend（桶 k）
    B->>C: isend（桶 k）
    C->>A: isend（桶 k）
    Note over A,C: 桶内 batch_isend_irecv 后统一 wait
    A-->>A: req.wait()
    B-->>B: req.wait()
    C-->>C: req.wait()
    Note over A,C: 桶 k 全部 wait 后，桶 k+1 才开始；<br/>桶间串行限制同时挂起的 P2P 数，<br/>同桶内仍可能存在环形依赖，<br/>依赖非阻塞 batch 与底层实现
```

### 7.6 收尾：从缓冲写回槽位

通信完成后进入收尾。收尾分三步，**顺序不能颠倒**（呼应 7.2 的源覆盖陷阱）：

1. **先做卡内拷贝对**：把 `_plan_intra_copies` 算出的 `(src, dst)` 全部执行完。此刻 src 槽位里的还是旧权重，因为远端写回尚未开始；
2. **再从接收缓冲写回远端目标**：每个需要接收的 expert 只收一份，落到 `recv_slot[expert]` 指向的接收缓冲，再 `weight[目标].copy_(buf[...])`。注意 P2P 版的收尾源是**接收缓冲**，而不是已填好的 weight 槽位；
3. **最后复制同 expert 的其余槽位**：同一 expert 在本卡的其余目标槽位，从刚就位的那个目标槽位（或缓冲）`copy_` 过去，不再收第二份。

作为对照，IPC 版的收尾才是 `weight[i].copy_(weight[src])`，即从已填好的 weight 槽位复制——它不需要接收缓冲，源权重始终可从镜像读到，所以不受这个顺序约束。

有几个易错点，踩过一次就会刻骨铭心：发送源要用 `_first_slot_per_expert(origin_local)`（本卡旧布局里持有的）；接收缺目标要用 `_first_slot_per_expert(current_local, skip=received)`（本卡新布局里需要、且本地没有的）；跨卡 rank 要用 `dist.get_global_rank(ep, rank)` 换算成全局 rank，直接用 EP 组内 rank 会发错人；同一 rank 在 senders/receivers 里只出现一次，否则会重复收发。

---

## 8. 单机 IPC 版：用镜像和两次 barrier 换掉通信

如果所有卡都在同一台机器上，可以做得更简单、更快。`expert_model_parallel_shuffle_inplace_intranode` 的前提是：各 rank 的权重通过 `symm_mem`/IPC 映射成"全员可读的镜像" `ipc_experts_weight[src_rank][...]`。镜像只有一层的量，逐层刷新、复用同一块内存。

关键在于**两次 barrier 划出三个阶段**。每层开头、结尾各一次 `ep.barrier().wait()`：

1. **第一次 barrier（等读完）**：确保所有 rank 都已读完上一层的镜像，之后才能安全地用本层新权重覆盖镜像。少了它，某个慢 rank 还在读上一层，镜像就被别人写穿了；
2. **本层镜像刷新**：各 rank 把自己的权重写进对端可见的镜像区；
3. **第二次 barrier（等写完）**：确保所有 rank 的本层镜像都已刷新完毕，之后任何人从镜像读都是新数据。

```mermaid
sequenceDiagram
    participant R0 as Rank 0
    participant M as 镜像区（一层量）
    participant R1 as Rank 1
    Note over R0,R1: 阶段一：大家都在读上一层镜像
    R0->>M: 读上一层
    R1->>M: 读上一层
    Note over R0,R1: barrier ①：等所有 rank 读完
    R0->>M: 写本层新权重
    R1->>M: 写本层新权重
    Note over R0,R1: barrier ②：等所有 rank 写完
    R0->>M: 从镜像读（卡内源 = mirror）
    R1->>M: 从镜像读（远端源 = IPC 镜像）
    Note over R0,R1: 阶段三：大家都可以读
```

于是读写之间被清晰地切成"大家都在读 → 大家都在写 → 大家都可以读"三个阶段，不会互相踩踏。有了镜像，搬运本身也变得简单：卡内拷贝的源从**自己的镜像** `mirror[src]` 读（而不是本卡权重，避免读到被覆盖后的值）；远端数据直接从 `ipc_experts_weight[src_rank][src_slot]` 拷；收尾时同一 expert 的其余槽位仍从已填好的槽位复制。

把两版并排对比，差异一目了然：

| 环节 | P2P 版 | Intranode 版 |
|---|---|---|
| 远端数据来源 | `recv_buffers` + `batch_isend_irecv` | 直接读 IPC 镜像 |
| 收尾拷贝的源 | 接收缓冲 `buf[...]` | 已填好的 `weight[src]` |
| 卡内拷贝的源 | 本卡权重 | 自己的镜像（防覆盖） |
| 同步机制 | 每桶 `req.wait()` | 两次 barrier |
| 适用范围 | 跨节点、通用 | 限单机、更快更简单 |
| 逐层复用的前提 | `recv_buffers` 按层复用，需各层 hidden_size 相同 | 镜像 `ipc_experts_weight` 按层复用，同样需各层 hidden_size 相同 |

读者可以体会：P2P 版用"缓冲 + 显式收发"解决源覆盖和跨卡传输，intranode 版用"镜像 + barrier"解决同样的问题。前者通用但要处理通信协议，后者受限但几乎不需要通信——这是同一目标在两种硬件前提下的两种取舍。

---

## 9. 把它们串起来：一次完整的 EPLB

现在把前面各节拼成一条流水线。`ExpertLoadBalancer.step` 会在推理过程中累积最近 N 步的 `tokens_per_expert`；当步数到达重排间隔（或 prefill 结束后触发一次），就启动一次完整的 EPLB：

```mermaid
flowchart LR
    A["推理中累积\ntokens_per_expert"] --> B["到达重排间隔\n或 prefill 结束"]
    B --> C["rebalance_experts_global\n冗余分配 + 物理排布"]
    C --> D["得到新三张表\n与 indices"]
    D --> E["shuffle 权重\nP2P 或 IPC"]
    E --> F["更新运行时映射\n与路由表"]
    F --> G["推理继续\n输出无变化"]
    G --> A
```

1. 统计得到 `tokens_per_expert`；
2. 调用 `rebalance_experts_global`，得到新的三张表和 `indices`（第 3、4 节）；
3. 用新旧 `physical_to_logical_map` 调用 `expert_model_parallel_shuffle_inplace`（或 intranode 版），把权重就地搬到新布局（第 6、7、8 节）；
4. 更新运行时映射与路由表，推理继续。

整个过程对模型输出无影响——只是把"同一份专家权重"换了个物理位置。也因此，它可以在线、周期性地跑，持续跟着数据分布漂移做适配。官方部署文档给出的典型配置（以所引版本为准，随 commit 可能调整）是：Prefill 每卡约 4 个冗余专家、窗口 100 步、每 1000 步重排一次；Decode 每卡 1 个冗余、窗口 1000 步、每 10000 步重排一次。

---

## 10. 回望：几个值得琢磨的设计点

走到这里，我们已经把两份代码从头到尾推了一遍。最后回望几个贯穿始终的设计点，它们比具体代码更值得带走。

**第一，贪心不是最优，但够用且快。** 副本分配是"反复劈最重块"的近似，物理排布等价于带容量约束的 makespan 调度（NP-hard）。实践中贪心 + 降序（LPT）已能把"最慢 rank / 平均"压到接近 1，在工程上是极划算的取舍。

**第二，确定性是刻意的、反复强化的。** 扰动偏置打破同分、`stable=True` 保留原序、argmin 同分取最小 ID——这些看似琐碎的细节，共同保证同一份输入永远得到同一份布局。对线上系统而言，可复现比"多压榨一点点"更重要。

**第三，原地搬运的不变式只有一条，但"保全"有两种做法。** 无论 P2P 版还是 IPC 版，正确性的核心都是"**任何写目标槽位之前，源数据已被保全**"。区别在于保全手段：远端来的数据靠 `recv_buffers`（P2P）或镜像（IPC）保全；而本卡内作为拷贝源的旧权重，P2P 版靠**执行顺序**保全（先做完所有卡内拷贝，再写远端目标，见 7.2/7.6），IPC 版则统一从镜像读、天然不受覆盖影响。只要"写之前源已保全"这条成立，写覆盖的顺序就不再影响正确性；一旦破坏它，就会读到写了一半的权重，出现极难定位的诡异 bug。

**第四，通信设计是在并发、死锁、显存之间做权衡。** 分桶数、优先机器内通信、用 broadcast 替代多对多（代码 TODO 里都写了）——这些优化的实质，都是尽量让"同一份数据少跨几次机、少发几遍"。

**第五，正确性可以也必须被验证。** 一个稳妥的做法是：造小规模用例（2~4 rank、capacity 2~4），记录 shuffle 前各 rank 各槽位的 `(layer, expert_id)` 标识与权重 hash；跑完 shuffle 后，按新 `physical_to_logical_map` 核对每个槽位的权重 hash 是否与旧布局中对应逻辑专家一致。这种"搬前搬后对账"的验证思路，可以迁移到任何原地数据重排的场景。

**最后一点提醒**：`recv_buffers` 的复用依赖"各层 hidden_size 相同"这一前提。这一点对 IPC 版同样成立——`ipc_experts_weight` 是 `ep_size × n` 个形状为 `[num_local_experts, hidden_size_i]` 的张量，并没有 layer 维度，`_shuffle_layer_intranode` 每层取 `mirror = ipc_experts_weight[ep_rank]` 后执行 `m.copy_(weight)`，逐层复用同一块 mirror。所以一旦各层 `hidden_size` 不同，P2P 版的缓冲和 IPC 版的镜像都会形状不匹配而报错，**两版都得改**（按层 lazy 分配、或按 `max(hidden_size)` 统一分配再加 offset 视图、或各层独立 buffer，代价是多占显存）。两版的差异只在"远端数据怎么拿"（缓冲 vs 镜像），并不改变"缓冲/镜像按层复用"这一共同前提——硬件前提变了，最优实现也跟着变。

---

## 附录　符号与命名速查

| 符号 | 含义 |
|---|---|
| `num_logical` | 逻辑专家数（模型定义） |
| `num_redundant` | 冗余副本数 |
| `num_physical` | 物理专家数 = `num_logical + num_redundant` |
| `ep_size` | 专家并行度（rank 数） |
| `capacity` | 每个 rank 的物理槽位数 |
| `num_ranks` | `num_physical // capacity` |
| `tokens_per_expert` | 历史负载统计 `[steps, layers, logical]` |
| `logical_count` | 每个逻辑专家的当前副本数，形状 `[layers, logical]` |
| `score` / `score_added` | 每副本当前负载 / 复制一次后的每副本负载，形状 `[steps, layers, logical]` |
| `weights` / `vectors` | 物理槽位视角的每副本负载 / 每副本每步负载，`[layers, physical]` / `[layers, physical, steps]`（由逻辑维经 `physical_to_logical_map` gather 而来） |
| `loads` / `peaks` / `occupancy` | 排布主循环状态：`[layers, ranks, steps]` / `[layers, steps]` / `[layers, ranks]` |
| `indices` | 物理排布结果：旧槽位的一个排列，形状 `[layers, physical]`，按 rank 分块 |
| `origin_local` / `current_local` | 本卡旧布局 / 新布局下各槽位的逻辑专家 |
| `DEEPINFER_REARRANGE_P2P_GROUPS` | P2P 分桶数，调节并发与死锁风险的旋钮 |


