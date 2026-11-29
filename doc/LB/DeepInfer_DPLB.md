# DeepInfer Load Balance

---

## 目录

1. [执行摘要](#1-执行摘要)
2. [全局架构](#2-全局架构)
3. [统一符号与核心概念](#3-统一符号与核心概念)
4. [Prefill Load Balancer](#4-prefill-load-balancer)
5. [Decode Load Balancer](#5-decode-load-balancer)
6. [Vision Encoder Load Balancer](#6-vision-encoder-load-balancer)
7. [跨层状态与消息流](#7-跨层状态与消息流)
8. [数值算例](#8-数值算例)
9. [附录：关键伪代码汇总](#9-附录关键伪代码汇总)

---

## 1. 执行摘要

DeepInfer 将大模型推理拆为三段**独立扩缩容**的执行单元：**Prefill**（计算密集、代价跨度极大）、**Decode**（显存带宽受限、长尾持续）、**Vision Encoder**（代价由图像分辨率决定、不可拆分）。三段的负载特征差异使得单一均衡策略必然在某一段失效。

贯穿三段设计的统一主线只有一条：

> **负载度量必须选取「真正决定 GPU 耗时的那个物理量」，而不是请求数。**

据此，三段分别选择：

| 均衡器 | 负载度量 | 路由范式 | 设计依据 |
|---|---|---|---|
| Prefill | 算力配额（换算为时间预算，纳秒） | 引擎**主动拉取** + 长度分桶 | 代价跨三个数量级，按请求数计会完全失真 |
| Decode | (请求数, 总 KV 长度) 二维向量 | 启发式**负相关配对** | 显存带宽受限，单维度均衡必翻车 |
| Vision | patch 数（路由时刻精确可知） | 机间随机 + 机内精确最少载 | 代价零成本预知且不可拆，无需预测 |

Prefill 侧最核心的两个机制：

- **动态 chunk 反解**：不设固定 chunk size，而是由每步时间预算通过拟合的二次代价模型 `cost(q, c)` **反向解出**本步能推进的最大 token 数 `q`，使每步 GPU 占用率恒定贴近 100%，同时步长时间确定可控。
- **步首预算对齐（组内 all-reduce MIN）**：DP 组在每步**反解之前**先对齐最紧的剩余预算，用轻微保守换取同步气泡的消除。

---

## 2. 全局架构

```mermaid
flowchart TB
    subgraph IN["入口层"]
        GW["API Gateway<br/>请求解析 · 模态判别"]
        Q["分级优先级队列<br/>4 桶 × 独立 FIFO"]
    end

    subgraph VIS["Vision Encoder 池"]
        direction LR
        VM1[" VE 机器 1<br/>GPU×N 各挂 1 个 VE"]
        VM2[" VE 机器 2<br/>GPU×N 各挂 1 个 VE"]
        VMK[" VE 机器 K<br/>GPU×N 各挂 1 个 VE"]
    end

    subgraph PF["Prefill 池（按桶动态划分引擎数）"]
        direction TB
        subgraph B0["Bucket 0：&lt;16K"]
            E0["Engine 组 · 配额上限 Q₀"]
        end
        subgraph B1["Bucket 1：16–64K"]
            E1["Engine 组 · 配额上限 Q₁"]
        end
        subgraph B2["Bucket 2：64–256K"]
            E2["Engine 组 · 配额上限 Q₂"]
        end
        subgraph B3["Bucket 3：≥256K"]
            E3["Engine 组 · 配额上限 Q₃"]
        end
    end

    subgraph DE["Decode 池（全局打平）"]
        direction LR
        DG0["Decode GPU 0<br/>(reqs=12, kv=180K)"]
        DG1["Decode GPU 1<br/>(reqs=45, kv=60K)"]
        DGN["Decode GPU N<br/>(reqs=28, kv=110K)"]
    end

    OUT["流式输出"]

    GW -->|"纯文本"| Q
    GW -->|"含图像"| VROUTE
    VROUTE[" VE 路由<br/>L1 随机选机<br/>L2 选 patch 最少的 GPU"] --> VM1
    VROUTE --> VM2
    VROUTE --> VMK
    VM1 -->|"embedding 回传"| Q
    VM2 -->|"embedding 回传"| Q
    VMK -->|"embedding 回传"| Q

    Q -->|"引擎按剩余配额拉取"| B0
    Q -->|"引擎按剩余配额拉取"| B1
    Q -->|"引擎按剩余配额拉取"| B2
    Q -->|"引擎按剩余配额拉取"| B3

    B0 -->|"prefill 完成 · KV 迁移"| DLB
    B1 -->|"prefill 完成 · KV 迁移"| DLB
    B2 -->|"prefill 完成 · KV 迁移"| DLB
    B3 -->|"prefill 完成 · KV 迁移"| DLB

    DLB["Decode LB<br/>(请求数, 总 KV) 二维配对"] --> DG0
    DLB --> DG1
    DLB --> DGN

    DG0 --> OUT
    DG1 --> OUT
    DGN --> OUT
```

**数据流主干**：请求进入后按是否含图像分流。图像走 VE 池生成 embedding 后回注队列；文本请求直接入分级队列。Prefill 引擎按桶**主动拉取**任务，完成预填充后 KV 缓存迁移至 Decode 池，由 Decode LB 按二维启发式落卡，进入自回归解码并流式输出。

注意三条链路的**调度范式完全不同**：Prefill 是拉（pull），Decode 是推（push），Vision 是两段式（随机推 + 精确推）。这不是设计不一致，而是由各段的代价可预知程度决定的。

---

## 3. 统一符号与核心概念

### 3.1 符号表

| 符号 | 含义 | 单位 |
|---|---|---|
| `L` | 请求总上下文长度（prompt + 已生成） | token |
| `B` | 桶索引，`B ∈ {0,1,2,3}` | — |
| `Q_b` | 桶 `b` 的单批算力配额上限 | ns |
| `D_b` | 桶 `b` 上一轮的算力配额需求（观测值） | ns |
| `N_b` | 分配给桶 `b` 的引擎数量 | 台 |
| `q` | 当前 prefill 步要推进的 token 数（**待求量**） | token |
| `c` | 该序列已计算的前缀长度 | token |
| `cost(q, c)` | 二次代价模型预测的本步耗时 | ns |
| `C_quota` | `compute_quota_limit`，本步可用时间预算（**组内 all-reduce MIN 后的统一值**） | ns |
| `C_budget` | 单步 token 硬上限 = 32,768 | token |
| `load_rank` | DP rank 当前配额负载 | ns |
| `R` | 解码请求数（并发） | 个 |
| `K` | 总 KV 缓存长度 | token |
| `p` | patch size（视觉编码器） | px |

### 3.2 算力配额（Compute Quota）

**配额是全系统统一的负载通货。** 一切「负载」都折算为纳秒级的 GPU 计算时间，而非请求数、token 数或显存占用。

这样做的必要性来自代价跨度：一次 16K 预填充与一次 256K 预填充，在请求数上等价（都是 1），在二次代价模型下耗时相差约 **256 倍**。任何以请求数为单位的均衡器在这类负载下都会产生极端倾斜。

### 3.3 桶边界设计

```
Bucket 0 :  L < 16K        → 短上下文，q² 项主导，吞吐敏感
Bucket 1 :  16K ≤ L < 64K  → 中上下文
Bucket 2 :  64K ≤ L < 256K → 长上下文，q·c 项开始显著
Bucket 3 :  L ≥ 256K       → 超长上下文，q·c 项主导，需独立隔离防 HOL
```

边界按 **4 倍等比** 递增。原因在于：二次代价模型中 `q·c` 交叉项使得相邻 4 倍长度区间的单步代价差异约一个数量级，等比分桶让每桶内部的代价动态范围大致恒定，从而使「桶内同质性」这一分桶有效性的前提成立。

---

## 4. Prefill Load Balancer

Prefill 侧是五层嵌套结构，从外到内逐层收紧决策粒度。

```mermaid
flowchart TD
    REQ["新请求到达<br/>总上下文长度 L"] --> CLASS{"L 落入哪一桶?"}
    CLASS -->|"L &lt; 16K"| HAS0["入 Bucket 0 队列"]
    CLASS -->|"16K ≤ L &lt; 64K"| HAS1["入 Bucket 1 队列"]
    CLASS -->|"64K ≤ L &lt; 256K"| HAS2["入 Bucket 2 队列"]
    CLASS -->|"L ≥ 256K"| HAS3["入 Bucket 3 队列"]

    HAS0 --> PULL
    HAS1 --> PULL
    HAS2 --> PULL
    HAS3 --> PULL

    PULL{"引擎剩余配额<br/>是否 ≥ 队首需求?"}
    PULL -->|"否 · 继续计算当前批"| AR
    PULL -->|"是"| PICK["跨 DP 组：选择所属桶中<br/>剩余配额最充裕的引擎"]
    PICK --> RANK["DP 组内：分配给<br/>配额负载最低的 rank"]
    RANK --> AR

    AR["DP 组内 all-reduce MIN<br/>C_quota ← min(rank 剩余预算)"]
    AR --> CALC["单卡：取队首序列<br/>解 cost(q,c) = C_quota<br/>取 q* = min(正根, 32768)"]
    CALC --> EXEC["执行 prefill 步<br/>推进 q* token"]
    EXEC --> UP["更新配额负载<br/>累加本轮 D_b"]
    UP --> REBAL{"到达重划周期?<br/>且冷却期已过"}
    REBAL -->|"是"| REDIST["按 D_b/ΣD 占比<br/>重新划分 N_b"]
    REBAL -->|"否"| PULL
    REDIST --> PULL
```

> **顺序要点**：`all-reduce(MIN)` 必须在反解 `q` **之前**完成。各 rank 用同一个 `C_quota` 反解各自的 `q`，再同步执行——顺序颠倒会用本地预算反解，直接产生同步气泡。详见 4.5。

### 4.1 第 1 层：分桶隔离

请求按 `L` 入桶，每桶拥有**独立的 FIFO 队列**和**独立的单批算力配额上限 `Q_b`**。

`Q_b` 的作用不是限流，而是**控制单批最大停顿**。不同桶的 `Q_b` 差异极大：短桶可以给较小的 `Q_b`（因为单 token 便宜，小预算也能推进很多 token），长桶必须给较大的 `Q_b`（否则二次方程解出的 `q` 会小到不足以覆盖 kernel 启动开销，退化成逐 token 计算）。

分桶的真实收益是**消除桶间 HOL 阻塞**：若无分桶，一个 256K 请求进入 FIFO 队首会让其后所有短请求等待数十倍于其自身计算时间。分桶后超长请求被关在 Bucket 3，只影响同桶请求。

### 4.2 第 2 层：引擎数按上一轮配额需求占比动态重划

每个统计周期结束时，计算各桶的引擎分配：

```
D_total = Σ_b D_b
N_b     = round( N_total × D_b / D_total )
```

并对 `N_b` 施加三项约束：

1. **下限约束**：`N_b ≥ 1`，保证每桶至少有 1 个引擎，避免某桶瞬时归零导致请求无限堆积。
2. **最小迁移粒度**：`|N_b(new) - N_b(old)| ≥ Δ_min` 才实际执行迁移，抑制小幅抖动引发的无效搬迁。
3. **冷却期**：重划后进入冷却窗口，窗口内不再重划。

**为什么用「上一轮」而非即时值**——这是本设计最关键的控制论细节：

```
即时反馈会形成正反馈振荡：
  桶2 多分 2 个引擎 → 桶2 排空变快 → D_2 骤降 → 下轮收回 2 个引擎
  → 桶2 堆积 → D_2 暴涨 → 下轮又加 2 个 → ……
```

用上一轮观测值相当于在控制回路中插入**一阶滞后**，把振荡系统变成收敛系统。代价是负载突变时收敛慢一个周期，这个代价远小于引擎反复迁移的冷启动成本（KV 池重建、权重重新驻留、cache 预热）。

```mermaid
stateDiagram-v2
    [*] --> 观测: 周期开始
    观测 --> 聚合: 收集各桶 D_b
    聚合 --> 判定: 计算 N_b(new)
    判定 --> 稳态: 变化量 < Δ_min 或 冷却中
    判定 --> 迁移: 变化量 ≥ Δ_min 且 冷却已过
    迁移 --> 预热: 引擎切换桶归属
    预热 --> 稳态: KV 池重建 · cache 预热完成
    稳态 --> 观测: 下一周期
    稳态 --> [*]: 池缩容
```

### 4.3 第 3 层：跨 DP 组拉取，且放弃前缀亲和

**这是与主流 LLM 路由最反直觉的一处设计。**

常规做法（vLLM / SGLang 系 router）会把相同前缀的请求粘到同一实例，靠 prefix cache 命中复用 KV，省掉重复计算。DeepInfer 的判断是：在长上下文 + 数据并行场景下，这笔收益**小于**它造成的负载倾斜损失。

原因有三：

- **热门前缀制造热点**。系统提示词、常用模板、被反复引用的长文档会形成极强的访问倾斜，被粘到的实例打满，其余实例空转。倾斜损失的规模是「整台机器闲置」，而 prefix cache 收益的规模只是「部分前缀重算」。
- **长上下文下前缀占比下降**。256K 请求中系统前缀可能只占 1%，命中的边际收益微弱，却要为此承担全局倾斜。
- **任意引擎都能命中任意前缀**。既然前缀计算不依赖本地状态（无粘性约束），位置自由度就可以**全部让给负载均衡**。这是放弃亲和的前置条件——若 KV 缓存是本地独占且不可迁移的，这个选择不成立。

调度范式因此反转为**拉取式**：

```mermaid
sequenceDiagram
    participant Q as 桶队列
    participant E1 as Engine 1 (桶2)
    participant E2 as Engine 2 (桶2)
    participant E3 as Engine 3 (桶2)

    Note over E1,E3: 各引擎维护剩余配额 remaining_quota
    E1->>Q: 拉任务（remaining=42ms）
    Q-->>E1: req_A（预测 38ms）✓ 装得下
    Note over E1: remaining ← 4ms
    E1->>Q: 再拉
    Q-->>E1: req_B（预测 21ms）✗ 装不下
    Note over E1: 停止拉取，进入计算

    E2->>Q: 拉任务（remaining=60ms）
    Q-->>E2: req_B（预测 21ms）✓
    Note over E2: remaining ← 39ms，继续拉

    par 并行执行
        E1->>E1: prefill 步（含 req_A）
        E2->>E2: prefill 步（含 req_B, req_C）
        E3->>E3: prefill 步（含 req_D..req_G）
    end

    Note over E1,E3: 算得多的自然少拿，算得少的自然多拿<br/>无需中心节点维护实时负载表
```

拉式调度的核心优势是**自均衡**：处理能力强的实例自动承担更多任务，处理能力弱的自动少拿，无需中心调度器维护全局实时负载视图。这在引擎数量大、执行时间方差高的场景下，比推送式调度少一个协调瓶颈和一份一致性难题。

> **拉取实现要点**：只检查本桶 FIFO **队首**一个请求——装得下就出队，装不下立即停止拉取。绝不能扫描整条队列去"挑一个装得下的"，否则后到的短请求会插队越过队首长请求，破坏 FIFO、在桶内重新引入 HOL 阻塞。

### 4.4 第 4 层：DP 组内部选配额负载最低的 rank

一个 batch 交给一个 DP 组后，组内按 `load_rank` 最小选择 rank。

`load_rank` 的口径必须与跨层统一——是**已分配配额的累计预测耗时**，不是请求数、不是当前 KV 占用：

```
load_rank = Σ_{r ∈ assigned(r)} predicted_cost(r)
```

两个请求数同为 4 的 rank，若一个装了 4 个 32K 请求、另一个装了 4 个 2K 请求，其真实负载相差近一个数量级。以请求数判定会把任务继续压给前者。

### 4.5 步首预算对齐与单卡 chunk 反解

**每个 prefill 步的固定顺序是：**

1. DP 组对所有 rank 的剩余预算做一次 `all-reduce(MIN)`，得到统一步预算 `C_quota`。
2. 各 rank 用同一个 `C_quota` 对各自队首序列反解本步可推进的 `q`。
3. 执行 chunk，更新 `rank.remaining_quota`。
4. 进入下一 DP 步，重新做 `all-reduce(MIN)`。

> **顺序不能反过来**：若先按本地剩余预算反解 `q`、再 all-reduce，则反解使用的预算不是组内统一预算，各 rank 步长不一致，会直接产生同步气泡。all-reduce 是反解的**前置步骤**，不是收尾步骤。

这是 Prefill 侧最核心的机制。

#### 步首预算对齐：all-reduce MIN（反解的前置步骤）

每个 prefill 步开始前，DP 组对各 rank 的剩余预算做一次 `all-reduce(MIN)`，取全组最小值作为统一步预算 `C_quota`。**无 pending 请求的 rank 也必须参与同一次 collective**（上报一个足够大的预算值，即不拉低 MIN），只是本步跳过执行——否则 collective 的参与 rank 集合不一致会导致死锁。

```mermaid
flowchart LR
    subgraph BEFORE["对齐前 · 各 rank 剩余预算"]
        R0["rank0: 3.2 ms"]
        R1["rank1: 8.7 ms"]
        R2["rank2: 1.4 ms"]
        R3["rank3: 5.1 ms"]
    end
    BEFORE --> AR["all-reduce MIN"]
    AR --> AFTER["统一预算 C_quota = 1.4 ms"]
    AFTER --> EX["全组按 1.4 ms 反解 q<br/>同步执行，同步结束"]
```

**为什么必须对齐**：DP 组内部存在同步点（AllGather / ReduceScatter），**组步长由最慢 rank 决定**。若各 rank 按自己的预算走：

```
rank2 用 1.4ms 算完 → 在同步点空等
rank1 用 8.7ms 算完 → 全组被拖住 8.7ms
rank2 的等待时间 = 8.7 - 1.4 = 7.3ms，纯浪费
```

对齐后所有人都按最紧的预算走，代价是 rank1 少算一些（略保守），收益是**同步气泡归零**。这是用少量利用率换取步长的确定性——对于需要稳定 TTFT 分位的在线服务，确定性本身就值钱。

**实现注意**：MIN 归约应走 NVLink / 高速互联，且需与计算流水重叠（在上一步的尾部发起），否则归约本身的延迟会吃掉收益。

#### 二次代价模型

```
cost(q, c) = a·q² + b·q·c + d·q + e·c + f
```

| 项 | 物理含义 |
|---|---|
| `a·q²` | 本次 chunk 内部的 self-attention（三角因果部分） |
| `b·q·c` | 本次 chunk 对已算前缀的 cross-attention —— **边际成本随前缀线性增长** |
| `d·q` | 线性层、FFN 的逐 token 开销 |
| `e·c` | 已有 KV 的读取开销 |
| `f` | kernel 启动、固定开销 |

系数 `a, b, d, e, f` 由离线 profiling 数据在目标硬件上最小二乘拟合得到，需按 GPU 型号分别拟合。

`q·c` 交叉项是**动态 chunk 存在的全部理由**：固定 chunk size 下，随着 `c` 增长，同样的 `q` 耗时不断上升，最终打穿时延预算。

#### 反解二次方程

给定步首对齐后的统一预算 `C_quota` 和当前前缀长度 `c`，求解 `q`：

```
a·q² + (b·c + d)·q + (e·c + f - C_quota) = 0

令  A = a
    B = b·c + d
    C = e·c + f - C_quota

判别式  Δ = B² - 4AC

若 Δ < 0  → 预算连最小推进都不足，退化为 q = q_min（至少前进一步，防死锁）
若 Δ ≥ 0 → q* = floor( (-B + √Δ) / (2A) )
```

最终取值：

```
q_final = min( max(q*, q_min), min(C_budget, L - c) )
```

若 `L - c < q_min`，则直接取 `q_final = L - c`，即最后不足 `q_min` 的尾块；避免 `clamp` 下界大于上界。

```mermaid
flowchart TD
    S["DP 步开始<br/>各 rank 汇报 remaining_quota"] --> AR["all-reduce(MIN)<br/>C_quota = min(rank.remaining_quota)"]
    AR --> CHK{"C_quota ≥ MIN_USEFUL_BUDGET<br/>且本 rank 有 pending?"}
    CHK -->|"否"| END["本步跳过执行<br/>仍参与下一次 collective"]
    CHK -->|"是"| CALC["取队首序列，已知 c<br/>组装 A=a, B=b·c+d, C=e·c+f-C_quota"]
    CALC --> DELTA{"Δ = B²-4AC<br/>Δ ≥ 0 ?"}
    DELTA -->|"Δ &lt; 0"| MINQ["q* = q_min<br/>预算不足，最小推进"]
    DELTA -->|"Δ ≥ 0"| ROOT["q* = floor((-B+√Δ)/2A)"]
    MINQ --> CLAMP
    ROOT --> CLAMP["q_final = min(max(q*, q_min),<br/>min(32768, L-c))"]
    CLAMP --> EXEC["执行该 chunk"]
    EXEC --> UPD["c ← c + q_final<br/>rank.remaining_quota ← rank.remaining_quota - 实际耗时"]
    UPD --> NEXT["进入下一 DP 步<br/>重新 all-reduce(MIN)"]
```

#### 数值稳定性要点 **【工程推演】**

- **浮点误差方向**：`floor` 之后必须再做一个 `cost(q_final, c) ≤ C_quota` 的回代校验，若因浮点误差略微超预算，则 `q_final -= 1` 重试。绝不能依赖解析解的直接取值。
- **Δ 接近 0**：此时 `√Δ` 的有效位数急剧损失，改用 `q = -B/(2A)`（顶点公式）而非求根公式。
- **A 接近 0**：若拟合出的 `a` 极小（短序列区间二次项不显著），方程退化为一次，`q = (C_quota - e·c - f)/(b·c + d)`。实现上应判断 `a` 的量级走不同分支。
- **q_min 死锁防护**：必须保证每步至少推进 `q_min` 个 token。否则会出现「预算太小 → q=0 → 不推进 → 下轮预算更小」的永久性停滞。这是本机制最容易踩的坑。

#### 为什么必须动态

| 场景 | 固定 chunk size | 动态反解 |
|---|---|---|
| 短前缀（`c` 小） | 预算大量剩余，GPU 空转 | `q` 自动放大，吃满预算 |
| 长前缀（`c` 大） | `q·c` 项暴涨，单 chunk 打穿 SLO | `q` 自动收缩，步长时间恒定 |
| 混合长度批 | 只能按最坏情况设小 chunk，普遍低效 | 每条序列各自解各自的 `q` |

反解法的效果是**把每步 GPU 占用率钉在接近 100%，同时把步长时间钉在预算之内**——两个通常互相冲突的目标同时达成。

---

## 5. Decode Load Balancer

### 5.1 与 Prefill 的本质差异

Decode 每步只产 1 个 token，计算量极小，**瓶颈从算力转移到显存带宽与 KV 缓存容量**。因此以算力配额为度量不再适用，需要换维度。

### 5.2 双维度度量

| 维度 | 决定的开销 | 单维度均衡的失效模式 |
|---|---|---|
| **请求数 `R`** | 每步 batch size → kernel 调度效率、GEMM 规模、CUDA graph 复用 | 只按 R 分：可能把 10 个 128K 请求塞进一张卡，显存带宽打爆 |
| **总 KV 长度 `K`** | attention 部分的开销 → 显存带宽压力、KV 容量占用 | 只按 K 分：可能给某卡塞 200 个短请求，batch 维度爆炸、调度开销压倒计算 |

两个维度**必须同时压平**，因为它们的乘积/组合才决定真实耗时，而二者在请求间是解耦的（短请求可以高并发，长请求通常低并发）。

### 5.3 负相关配对启发式（DualPath 组内调度）

路由范围：所有解码实例的**所有 GPU 全局打平**，不做实例亲和、不做 DP 组亲和。

```mermaid
flowchart TD
    REQ["待路由解码请求<br/>长度 L_req"] --> S{"L_req 判为<br/>短请求还是长请求?"}

    S -->|"短请求<br/>KV 增量小"| SHORT["目标画像：<br/>R 低（并发少）但 K 高（KV 长）"]
    S -->|"长请求<br/>KV 增量大且持续增长"| LONG["目标画像：<br/>K 低（KV 短，有容量余量）"]

    SHORT --> SCORE1["在所有 GPU 中选<br/>argmin( R ) · 在 K 高的卡中优先<br/>即：用请求数补平 KV 富余"]
    LONG --> SCORE2["在所有 GPU 中选<br/>argmin( K )<br/>即：把增长压力交给容量最足的卡"]

    SCORE1 --> CHK
    SCORE2 --> CHK
    CHK{"落卡后是否触发<br/>KV 容量水位告警?"}
    CHK -->|"是"| EVICT["触发抢占/换出<br/>或降级拒绝"]
    CHK -->|"否"| PLACE["落卡 · 更新 (R, K)"]
    EVICT --> PLACE
```

**启发式的内在逻辑**：

- **短请求 → (R 低, K 高) 的卡**。短请求 KV 增量小，对显存带宽压力轻，正好填进「KV 已经很长但请求数少」的卡。它在 K 维度上不添乱，在 R 维度上把这张卡补平。
- **长请求 → (K 低) 的卡**。长请求会持续吃 KV 容量且注意力开销随长度增长，必须留给容量余量最大的卡。

本质是 **A 维度的富余去补 B 维度的亏空**，让每张卡的 `(R, K)` 二维向量尽量收敛到同一条均衡线上，而不是各自压平一个维度。

### 5.4 打分函数 **【工程推演】**

DualPath 组内调度的完整打分式未公开，一个满足上述语义的可实现形式是归一化加权距离：

```
score(gpu, req) = w_R · (R_gpu + 1 - α·is_short(req)) / R_max
                + w_K · (K_gpu + L_req) / K_max

选择 argmin score
```

其中 `is_short` 项实现「短请求偏好低并发卡」，`(K_gpu + L_req)` 项实现「长请求避开高 KV 卡」，`w_R / w_K` 按实测的 batch 维度与注意力维度耗时占比标定。

需注意这套启发式的**固有张力**：短请求偏好高 KV 卡，会让高 KV 卡的 K 进一步上升。因此必须配合 KV 容量硬水位作为约束边界，启发式只在水位之内生效。

---

## 6. Vision Encoder Load Balancer

### 6.1 为什么单独设池

视觉编码的负载特征与前两段都不同：

- 代价由**图像分辨率**决定，与 token 数无关；
- **不可 chunk 拆分**——一次 ViT 前向是原子操作；
- 代价在路由时刻**精确可知**，无需模型预测。

第三条是关键差异：Prefill 需要二次模型估计耗时，Decode 需要二者联合启发式，而 Vision **可以直接算出确切代价**。这决定了它可以采用最精确的策略而无需承担预测误差。

### 6.2 两级路由

```mermaid
flowchart LR
    subgraph PFM["预填充机器"]
        IMG["待编码图像<br/>width × height"]
    end

    IMG --> PC["计算 patch 数<br/>P = (width/patch)×(height/patch)<br/>零成本 · 精确"]

    PC --> L1{"L1：机器粒度<br/>随机选一台 VE 机器"}
    L1 --> VMX["选中的 VE 机器"]
    VMX --> L2{"L2：机内选 GPU<br/>argmin 当前在途 patch 数"}
    L2 --> G0["GPU0: 1.2M patches"]
    L2 --> G1["GPU1: 0.4M patches ✓"]
    L2 --> G2["GPU2: 2.1M patches"]
    G1 --> ENC["执行 ViT 前向<br/>生成 embedding"]
    ENC --> RET["embedding 回传预填充机器"]
    RET --> CONT["进入 LLM 主流程 prefill"]
```

**L1 — 机器粒度随机选择**

预填充机器需要编码图像时，**随机**挑一台视觉编码器机器（该机器的每张卡各挂一个视觉编码器）。

这里用随机而非 least-loaded 是有意为之：

- 视觉编码请求**数量大、单个代价小**，随机分配在统计意义下已足够均衡（大数定律下各机落差不显著）；
- 维护一张跨机全局 VE 负载表的通信频率与请求频率同量级，同步开销会抵消均衡收益；
- 随机选择**无状态**，天然避免了负载表的一致性与过期问题。

**L2 — 机内按 patch 数精确最少载**

选定机器后，交给当前处理 patch 数最少的 GPU：

```
P(img) = (width / patch_size) × (height / patch_size)

target_gpu = argmin_{g ∈ machine} in_flight_patches(g)
```

机内是**单机局部状态**，读取成本极低（一次原子读），因此这里可以用精确的 least-loaded，而不必像 L1 那样退化为随机。

**L1 随机 + L2 精确**这个组合不是随意的：它精确对应了「跨机状态昂贵、机内状态廉价」的拓扑现实。

### 6.3 patch 数作为负载度量的优势

| 特性 | 说明 |
|---|---|
| 零成本 | 从图像尺寸直接算出，不需执行、不需 profiling |
| 精确 | 无模型拟合误差，ViT 计算量与 patch 数严格线性 |
| 可累加 | 在途 patch 数可用原子计数器维护，`dispatch` 时加、`done` 时减 |
| 无需预测 | 与 Prefill 的二次模型、Decode 的启发式形成鲜明对比 |

这是三段中**唯一能做到零误差负载预估**的一段，因此也是三段中调度最简单的一段。

---

## 7. 跨层状态与消息流

```mermaid
sequenceDiagram
    participant C as Client
    participant GW as Gateway
    participant VE as VE 池
    participant PQ as 桶队列
    participant PE as Prefill Engine
    participant DLB as Decode LB
    participant DE as Decode GPU
    participant CTRL as 重划控制器

    C->>GW: 请求（prompt + 可选图像）
    alt 含图像
        GW->>VE: 随机选机
        VE->>VE: 算 P=(w/p)×(h/p)
        VE->>VE: 机内选 in-flight patch 最少的 GPU
        VE-->>GW: embedding
    end
    GW->>GW: 计算 L，判定桶 B
    GW->>PQ: 入 Bucket B 队列

    loop 引擎拉取循环
        PE->>PQ: 查询队首预测耗时
        alt remaining_quota ≥ 预测耗时
            PQ-->>PE: 派发请求
        else 装不下
            PQ-->>PE: 空
        end
    end

    PE->>PE: all-reduce(MIN) 对齐组内预算 → C_quota
    PE->>PE: 解 cost(q,c)=C_quota → q_final
    PE->>PE: 执行 chunk，推进 q_final

    PE->>PE: prefill 完成，产出 KV
    PE->>DLB: KV 迁移 + (R, K) 画像
    DLB->>DLB: 短→(R低,K高) / 长→(K低)
    DLB->>DE: 落卡
    DE-->>C: 流式 token 输出

    Note over PE: 周期末上报 D_b
    PE->>CTRL: 上报 D_b
    CTRL->>PE: 下一周期按 D_b/ΣD 重划 N_b
```

### 状态同步清单

| 状态 | 生产者 | 消费者 | 同步方式 | 一致性要求 |
|---|---|---|---|---|
| `D_b`（桶配额需求） | Prefill engine | 重划控制器 | 周期上报聚合 | **允许滞后一轮**（设计如此） |
| `remaining_quota` | Prefill engine 自身 | 自身 + 拉取调度 | 本地 | 强一致（单写者） |
| `C_quota` | DP 组 | 组内 rank | all-reduce MIN（步首，反解前） | 强一致（每步同步） |
| `(R, K)` | Decode GPU | Decode LB | 周期上报 / 事件驱动 | 最终一致，容忍过期 |
| `in_flight_patches` | VE GPU | 机内调度器 | 原子计数 | 强一致（单机内） |
| `load_rank` | DP rank | 组内调度 | 本地 / 组内广播 | 强一致 |

注意**一致性要求的分层**：跨机的 `(R, K)` 容忍最终一致（过期一个周期只导致轻微次优落卡），而组内的 `C_quota` 和 `load_rank` 必须强一致（不一致直接导致同步气泡或倾斜）。这与「跨机状态昂贵、机内状态廉价」的同一条拓扑现实一致。

---

## 8. 数值算例

### 8.1 算例 A：动态 chunk 反解

**设定**（数值为示意，用于展示机制，非真实 profiling 结果）：

```
a = 3.0e-6 ns/token²      b = 2.0e-6 ns/token²
d = 4.0e-3 ns/token       e = 2.0e-3 ns/token
f = 5.0e5 ns（≈0.5 ms 固定开销）
C_quota = 20,000,000 ns（20 ms）    c = 32,768（已完成一个满 chunk）
```

**组装系数**：

```
A = a              = 3.0e-6
B = b·c + d        = 2.0e-6 × 32768 + 4.0e-3 = 0.065536 + 0.004 = 0.069536
C = e·c + f - C_quota
  = 2.0e-3 × 32768 + 5.0e5 - 2.0e7
  = 65.536 + 500,000 - 20,000,000
  = -19,499,934.464
```

**求根**：

```
Δ = B² - 4AC
  = 0.069536² - 4 × 3.0e-6 × (-19,499,934.464)
  = 0.004835 + 233.999214
  = 234.004049
√Δ ≈ 15.2972

q* = (-0.069536 + 15.2972) / (2 × 3.0e-6)
   = 15.227664 / 6.0e-6
   ≈ 2,537,944
```

**这个结果远超 32,768，说明什么？** 说明在 `c = 32K`、预算 20ms 的设定下，二次项尚未成为约束，**token 硬上限 `C_budget` 才是活跃约束**。于是：

```
q_final = min(2,537,944, 32,768) = 32,768
```

**换一个更长的场景**才能看到二次项发力。设 `c = 262,144`（256K 前缀），预算仍为 20 ms：

```
B = 2.0e-6 × 262144 + 0.004 = 0.524288 + 0.004 = 0.528288
C = 2.0e-3 × 262144 + 500,000 - 20,000,000 = 524.288 + 500,000 - 20,000,000 = -19,499,476
Δ = 0.528288² + 12e-6 × 19,499,476 = 0.279089 + 233.994 = 234.273
√Δ = 15.3066
q* = (-0.528288 + 15.3066) / 6.0e-6 = 14.7783 / 6.0e-6 ≈ 2,463,054
```

仍被 32K 上限夹住。这揭示了一个**重要工程结论**：在示例系数与 20 ms 预算下，32,768 的 token 硬上限通常是**主导约束**；二次项主要在超长前缀叠加更小时间预算时成为活跃约束。动态反解的真正价值是兜底：当硬件更慢、预算更紧或前缀极长时自动收缩 `q`，防止打穿 SLO。固定 chunk 方案在这些场景只能靠人工下调 chunk size，而那是全局静态的、无法适应批内长度差异。

### 8.2 算例 B：all-reduce MIN 的收益

```
rank0 剩余预算 3.2 ms → 可反解 q = 4,096
rank1 剩余预算 8.7 ms → 可反解 q = 11,264
rank2 剩余预算 1.4 ms → 可反解 q = 1,792
rank3 剩余预算 5.1 ms → 可反解 q = 6,528
```

| 策略 | 组步长 | rank2 空闲 | rank1 空闲 |
|---|---|---|---|
| 各 rank 用自己预算 | 8.7 ms（由 rank1 决定） | 7.3 ms | 0 |
| all-reduce MIN (1.4 ms) | 1.4 ms | 0 | 0 |

单步节省 **7.3 ms**。若每秒执行 50 个 prefill 步，累计节省 **365 ms/秒**——这是纯粹的吞吐收益，且不牺牲任何时延目标。

代价：rank1/3 本步少算了 token，其工作被推到后续步骤。总工作量不变，但分布更均匀。

### 8.3 算例 C：桶间引擎重划

某周期末观测到的配额需求：

```
D_0 = 120 ms    D_1 = 300 ms    D_2 = 380 ms    D_3 = 200 ms
D_total = 1000 ms      N_total = 20 台
```

```
N_0 = round(20 × 0.12) = 2      （下限约束：≥1 ✓）
N_1 = round(20 × 0.30) = 6
N_2 = round(20 × 0.38) = 8
N_3 = round(20 × 0.20) = 4
```

若上一周期为 `(3, 6, 7, 4)`，则 Bucket 0 需减 1 台、Bucket 2 需加 1 台。

若设定 `Δ_min = 2`，则 `|3-2| = 1 < 2`，**本周期不执行迁移**——这正是抑制抖动的设计意图。只有在需求持续偏离后才会实际搬迁。

### 8.4 算例 D：Vision patch 数与负载均衡

```
图像 A: 3840 × 2160, patch_size = 14 → (274) × (154) = 42,196 patches
图像 B: 1920 × 1080, patch_size = 14 → (137) × (77)  = 10,549 patches
图像 C:  720 × 1280, patch_size = 14 → (51) × (91)   =  4,641 patches
```

同一张机器内三张卡的在途负载（先到 A、C，现路由 B）：

```
GPU0: 42,196   GPU1: 4,641   GPU2: 0
→ 选 GPU2（argmin）
→ 路由后 GPU2 = 10,549，三者标准差显著低于选 GPU0/GPU1
```

负载比最大达 **9:1**（42196 vs 4641），若随机落卡，期望 imbalance 约为总负载的 20%+；按 patch 数精确选卡可将其压到接近 0（仅剩在途任务完成时间差带来的瞬时偏差）。

---

## 9. 附录：关键伪代码汇总

### A. Prefill 主循环

```python
def solve_chunk(c, C_quota, remaining):
    """给定统一预算 C_quota 与前缀长度 c，反解本步可推进的 token 数 q。"""
    A = cost_model.a
    B = cost_model.b * c + cost_model.d
    C = cost_model.e * c + cost_model.f - C_quota

    if A > 1e-12:
        disc = B * B - 4 * A * C
        if disc < 0:
            q = Q_MIN                              # 死锁防护
        elif abs(disc) < 1e-9 * B * B:
            q = int(-B / (2 * A))                  # 顶点公式，防有效位损失
        else:
            q = int((-B + math.sqrt(disc)) / (2 * A))
    else:
        denom = cost_model.b * c + cost_model.d
        if denom > 0:
            q = int((C_quota - cost_model.e * c - cost_model.f) / denom)  # 退化一次
        else:
            q = Q_MIN

    upper = min(C_BUDGET, remaining)
    if upper <= 0:
        return 0
    if upper < Q_MIN:
        return upper                               # 尾块不足 q_min

    q = min(max(q, Q_MIN), upper)

    # 回代校验：浮点误差不允许越界
    while q > Q_MIN and cost_model.eval(q, c) > C_quota:
        q -= 1
    # 若 cost(Q_MIN, c) 仍大于 C_quota，保留 Q_MIN 防死锁；本步可能轻微超预算。
    return q


def prefill_engine_loop(engine, buckets):
    rank = engine.rank
    while running:
        # ---- 跨 DP 组：只检查本桶 FIFO 队首，装不下就停止拉取（不扫全队列）----
        q = buckets[engine.bucket].queue
        if q and engine.remaining_quota >= cost_model.predict_total(q.head()):
            req = q.popleft()
            target = min(engine.dp_ranks, key=lambda r: r.load)
            target.assign(req)
            engine.remaining_quota -= cost_model.predict_total(req)

        # ---- 步首：DP 组 all-reduce(MIN)，必须在反解之前 ----
        # 无 pending 的 rank 也必须参与同一次 collective（上报大预算，不拉低 MIN），
        # 只是本步跳过 execute；否则参与 rank 集合不一致会死锁。
        aligned_quota = all_reduce_min(
            engine.dp_group,
            engine.remaining_quota if rank.has_pending() else BIG_QUOTA,
        )

        if rank.has_pending() and aligned_quota >= MIN_USEFUL_BUDGET:
            seq = rank.queue.peek()
            c = seq.prefix_len
            remaining = seq.total_len - c
            q_tokens = solve_chunk(c, aligned_quota, remaining)

            if q_tokens > 0:
                actual_ns = rank.execute_chunk(seq, q_tokens)
                engine.remaining_quota -= actual_ns
                seq.prefix_len += q_tokens
                if seq.done:
                    rank.queue.pop()

        engine.report_bucket_demand()
```

### B. 桶间引擎重划

```python
def rebalance_engines(buckets, engines, cooldown, delta_min):
    if cooldown.active:
        return
    D = {b: buckets[b].demand_last_round for b in buckets}
    total = sum(D.values()) or 1
    N_total = len(engines)

    new_N = {b: max(1, round(N_total * D[b] / total)) for b in buckets}
    new_N = fix_sum_constraint(new_N, N_total)          # 修正舍入使总和守恒

    for b in buckets:
        diff = new_N[b] - len(buckets[b].engines)
        if abs(diff) < delta_min:                        # 抑制抖动
            continue
        if diff > 0:
            migrate(engines_from_oversized_buckets(diff), to=buckets[b])
        else:
            migrate(buckets[b].engines[:(-diff)], to=most_needed_bucket())
            buckets[b].engines = buckets[b].engines[(-diff):]

    cooldown.reset()                                     # 用上一轮值 ⇒ 一阶滞后，保证收敛
```

### C. Decode 二维启发式路由

```python
def route_decode(req, decode_gpus, w_R=0.5, w_K=0.5):
    R_max = max(g.R for g in decode_gpus) or 1
    K_max = max(g.K for g in decode_gpus) or 1
    is_short = req.length < SHORT_THRESHOLD

    def score(g):
        # 短请求偏好 (R 低, K 高) 的卡；长请求避开 K 高的卡
        r_term = (g.R + 1 - (0.8 if is_short else 0.0)) / R_max
        k_term = (g.K + req.length) / K_max
        return w_R * r_term + w_K * k_term

    candidates = [g for g in decode_gpus if g.K + req.length < g.KV_HARD_WATERMARK]
    if not candidates:                                   # 硬水位兜底
        candidates = spillover_or_reject(req, decode_gpus)

    target = min(candidates, key=score)
    target.R += 1
    target.K += req.length
    return target
```

### D. Vision 两级路由

```python
PATCH = 14

def patches_of(img):
    return (img.width  // PATCH) * (img.height // PATCH)     # 零成本、精确

def route_vision(img, ve_machines):
    P = patches_of(img)
    machine = random.choice(healthy(ve_machines))            # L1：随机，无状态
    gpu = min(machine.gpus, key=lambda g: g.in_flight)       # L2：机内精确 least-loaded

    try:
        gpu.in_flight += P
        emb = gpu.vit_encode(img)                            # 原子操作，不可 chunk
        return emb
    finally:
        gpu.in_flight -= P                                   # 异常路径也必须回滚，防泄漏
```
