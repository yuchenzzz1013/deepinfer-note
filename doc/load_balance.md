# DeepInfer Load Balance（Prefill 预算对齐顺序修正版）

> 本副本基于 `/data/inputs/load_balance.md` 做最小一致性修正。核心结论：**你的判断成立**。Prefill 正式执行步必须是：
>
> `本地拉取并预扣 → all-reduce MIN 得到 C_step → 用 C_step 反解 q → 整组同步执行 → 按 predicted − actual 修正`
>
> 原文第4.5节正文本来就是这个意思，但第4.3节总流程图把 `CALC` 放在 `AR` 前，第4.5节末流程图又把“进入 all-reduce”画成执行后的本步回边，造成顺序矛盾。以下仅同步修正相关符号、流程图、状态流和伪代码，不扩展其余章节设计。预算口径采用：**拉取时扣预测值，执行后按 predicted − actual 修正**。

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
10. [本次修订说明](#10-本次修订说明)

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
- **步首 all-reduce MIN**：DP 组在正式步开始时，对各 rank 的本地剩余预算取最小值，形成全组统一的 `C_step`；各 rank 再用 `C_step` 反解自己的 `q`。用轻微保守换取同步气泡的消除。

> **顺序不变量**：`拉取（本地检查/预扣） → 步首 all-reduce MIN → 反解 q → 同步执行 → 步末修正`。任何把正式步的 `CALC` 放在 `AR` 之前的写法均视为笔误。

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

**数据流主干**：请求进入后按是否含图像分流。图像走 VE 池生成 embedding 后回注队列；文本请求直接入分级队列。Prefill 引擎按桶**主动拉取**任务；拉取阶段只做本地容量检查和预扣。正式步先由 DP 组对齐预算，再反解并同步执行。完成后 KV 缓存迁移至 Decode 池，由 Decode LB 按二维启发式落卡，进入自回归解码并流式输出。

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
| `b_i` | rank `i` 的本地剩余预算；拉取预扣与步末修正的唯一写入对象 | ns |
| `C_step` | 本正式步的 DP 组统一预算，等于 `all-reduce(MIN)` 结果 | ns |
| `P_i` | rank `i` 本正式步已拉取请求的预测耗时累计 | ns |
| `A_i` | rank `i` 本正式步实际执行耗时累计 | ns |
| `q` | 当前 prefill 步要推进的 token 数（**待求量**） | token |
| `c` | 该序列已计算的前缀长度 | token |
| `cost(q, c)` | 二次代价模型预测的本步耗时 | ns |
| `C_budget` | 单步 token 硬上限 = 32,768 | token |
| `load_rank` | DP rank 当前配额负载 | ns |
| `R` | 解码请求数（并发） | 个 |
| `K` | 总 KV 缓存长度 | token |
| `p` | patch size（视觉编码器） | px |

### 3.2 算力配额（Compute Quota）

**配额是全系统统一的负载通货。** 一切「负载」都折算为纳秒级的 GPU 计算时间，而非请求数、token 数或显存占用。

这样做的必要性来自代价跨度：一次 16K 预填充与一次 256K 预填充，在请求数上等价（都是 1），在二次代价模型下耗时可能相差两个数量级以上。任何以请求数为单位的均衡器在这类负载下都会产生极端倾斜。

### 3.3 桶边界设计

```text
Bucket 0 :  L < 16K        → 短上下文，q² 项主导，吞吐敏感
Bucket 1 :  16K ≤ L < 64K  → 中上下文
Bucket 2 :  64K ≤ L < 256K → 长上下文，q·c 项开始显著
Bucket 3 :  L ≥ 256K       → 超长上下文，q·c 项主导，需独立隔离防 HOL
```

边界按 **4 倍等比** 递增，目标是让每桶内部的代价动态范围大致恒定，使“桶内同质性”这一分桶有效性的前提成立。

---

## 4. Prefill Load Balancer

Prefill 侧是五层嵌套结构，从外到内逐层收紧决策粒度。

### 4.1 第 1 层：分桶隔离

请求按 `L` 入桶，每桶拥有**独立的 FIFO 队列**和**独立的单批算力配额上限 `Q_b`**。

`Q_b` 的作用不是限流，而是**控制单批最大停顿**。不同桶的 `Q_b` 差异极大：短桶可以给较小的 `Q_b`；长桶必须给较大的 `Q_b`，否则二次方程解出的 `q` 会小到不足以覆盖 kernel 启动开销。

分桶的真实收益是**消除桶间 HOL 阻塞**：若无分桶，一个 256K 请求进入 FIFO 队首会让其后所有短请求等待数十倍于其自身计算时间。分桶后超长请求被关在 Bucket 3，只影响同桶请求。

### 4.2 第 2 层：引擎数按上一轮配额需求占比动态重划

每个统计周期结束时，计算各桶的引擎分配：

```text
D_total = Σ_b D_b
N_b     = round( N_total × D_b / D_total )
```

并对 `N_b` 施加三项约束：

1. **下限约束**：`N_b ≥ 1`。
2. **最小迁移粒度**：`|N_b(new) - N_b(old)| ≥ Δ_min` 才实际执行迁移。
3. **冷却期**：重划后进入冷却窗口，窗口内不再重划。

用“上一轮”而不是即时值，是在控制回路中插入一阶滞后，避免“多分引擎 → 队列排空 → 收回引擎 → 再堆积”的正反馈振荡。代价是负载突变时收敛慢一个周期，但通常低于引擎反复迁移的冷启动成本。

### 4.3 第 3 层：跨 DP 组拉取，且放弃前缀亲和

常规 LLM router 会把相同前缀的请求粘到同一实例，以 prefix cache 命中复用 KV。DeepInfer 在长上下文 + 数据并行场景下的判断是：这笔收益可能小于它造成的负载倾斜损失，因此采用**拉取式**调度。

拉取阶段与正式执行阶段必须分开：

- **拉取阶段是本地行为**：rank `i` 读取 `b_i`，对请求剩余长度估算 `p_r = cost(L_r - c_r, c_r)`；若 `b_i ≥ p_r`，则出队并立即执行 `b_i ← b_i − p_r`、`P_i ← P_i + p_r`。不发起跨 rank 的 all-reduce。
- **正式步才做组对齐**：拉取关闭后，DP 组做一次步首 `all-reduce(MIN)`，得到 `C_step`。

拉取阶段不插入集合通信，是因为各 rank 的拉取次数由本地队列决定；不定的集体调用会让 rank 间调用次数错配，严重时造成挂死，也会破坏拉取式调度的自均衡。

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

    PULL{"本地拉取：b_i ≥ 队首预测 p_r?"}
    PULL -->|"否 · 关闭本批，进入正式步"| AR["① 步首 all-reduce MIN<br/>C_step ← min(b_0..b_n₋₁)"]
    PULL -->|"是"| PICK["跨 DP 组：选择所属桶中<br/>剩余配额最充裕的引擎"]
    PICK --> RANK["DP 组内：分配给<br/>配额负载最低的 rank"]
    RANK --> PRE["预扣 b_i ← b_i − p_r<br/>P_i ← P_i + p_r（本地，不通信）"]
    PRE --> PULL

    AR --> CALC["② 各 rank 以 C_step<br/>反解自己的 q_i"]
    CALC --> EXEC["③ 整组同步执行 prefill 步<br/>推进 q_i token"]
    EXEC --> UP["④ 修正 b_i ← b_i + (P_i − A_i)<br/>P_i,A_i 归零；累加 D_b"]
    UP --> REBAL{"到达重划周期?<br/>且冷却期已过"}
    REBAL -->|"是"| REDIST["按 D_b/ΣD 占比<br/>重新划分 N_b"]
    REBAL -->|"否"| PULL
    REDIST --> PULL
```

```mermaid
sequenceDiagram
    participant Q as 桶队列
    participant E1 as Engine 1 (桶2)
    participant E2 as Engine 2 (桶2)
    participant E3 as Engine 3 (桶2)

    Note over E1,E3: 各引擎维护本地剩余预算 b_i
    E1->>Q: 拉任务（b_i=42ms）
    Q-->>E1: req_A（预测 38ms）✓ 装得下
    Note over E1: b_i ← 4ms；P_i += 38ms
    E1->>Q: 再拉
    Q-->>E1: req_B（预测 21ms）✗ 装不下
    Note over E1: 停止拉取，进入正式步

    E2->>Q: 拉任务（b_i=60ms）
    Q-->>E2: req_B（预测 21ms）✓
    Note over E2: b_i ← 39ms，继续拉

    Note over E1,E3: ① 步首 all-reduce MIN：全组得到同一个 C_step
    Note over E1,E3: ② 各 rank 用 C_step 反解 q_i
    par ③ 整组同步执行
        E1->>E1: prefill 步（含 req_A）
        E2->>E2: prefill 步（含 req_B, req_C）
        E3->>E3: prefill 步（含 req_D..req_G）
    end
    Note over E1,E3: ④ b_i ← b_i + (P_i − A_i)
```

拉式调度的核心优势是**自均衡**：处理能力强的实例自动承担更多任务，处理能力弱的自动少拿，无需中心调度器维护全局实时负载视图。

### 4.4 第 4 层：DP 组内部选配额负载最低的 rank

一个请求跨 DP 组选择引擎后，在目标 DP 组内按 `load_rank` 最小选择 rank。

`load_rank` 的口径必须与跨层统一——是**已分配配额的累计预测耗时**，不是请求数、不是当前 KV 占用：

```text
load_rank = Σ_{r ∈ assigned(r)} predicted_cost(r)
```

`load_rank` 回答“请求分给谁”，`b_i` 回答“本步能跑多久”；二者同源但生命周期不同。请求完成时也应按 `(P−A)` 口径修正 `load_rank`，避免只增不减。

### 4.5 第 5 层：步首预算对齐，再从预算反解 chunk size

#### 二次代价模型

```text
cost(q, c) = a·q² + b·q·c + d·q + e·c + f
```

| 项 | 物理含义 |
|---|---|
| `a·q²` | 本次 chunk 内部的 self-attention（三角因果部分） |
| `b·q·c` | 本次 chunk 对已算前缀的 cross-attention，边际成本随前缀线性增长 |
| `d·q` | 线性层、FFN 的逐 token 开销 |
| `e·c` | 已有 KV 的读取开销 |
| `f` | kernel 启动、固定开销 |

系数 `a, b, d, e, f` 应由目标硬件上的离线 profiling 拟合，并按 GPU 型号分别维护。

#### 正式步执行顺序

```text
# 每个正式 prefill 步执行一次
C_step = all_reduce_min([b_0, b_1, ..., b_{n-1}])   # ① 先对齐；全组同值
q_i    = solve_q(C_step, c_i)                       # ② 后反解；纯本地，含回代校验与 clamp
A_i    = execute_chunk(q_i)                         # ③ 整组同步执行
b_i   ← b_i + (P_i − A_i)                           # ④ 按预测与实际的差修正
P_i   ← 0; A_i ← 0; c_i ← c_i + q_i
b_i   ← max(b_i, −Q_b)                              # 防御性下界，避免长期负预算锁死
```

`all-reduce(MIN)` 的输入是各 rank 同物理量（纳秒）的本地剩余预算；输出 `C_step` 才是全组共同可行的时间上界。若先按各自的本地预算反解 `q`，再归约，归约输入已经被各 rank 不同的前缀 `c` 污染，无法形成一致的组步长保证。

#### 反解二次方程

给定统一步预算 `C_step` 和当前前缀长度 `c`，求解 `q`：

```text
a·q² + (b·c + d)·q + (e·c + f − C_step) = 0

令  A = a
    B = b·c + d
    C = e·c + f − C_step

判别式  Δ = B² − 4AC

若 Δ < 0  → q* = q_min（至少前进一步，防死锁）
若 Δ ≥ 0 → q* = floor((−B + √Δ) / (2A))
```

最终取值：

```text
q_final = clamp(q*, q_min, min(C_budget, L − c))
        = clamp(q*, q_min, min(32768, 剩余未算 token))
```

```mermaid
flowchart TD
    S["开始正式 prefill 步<br/>拉取已完成并预扣"] --> AR["① all-reduce MIN<br/>C_step = min_i b_i"]
    AR --> CALC["② 组装系数<br/>A=a, B=b·c+d, C=e·c+f−C_step"]
    CALC --> DELTA{"Δ = B²−4AC<br/>Δ ≥ 0 ?"}
    DELTA -->|"Δ &lt; 0"| MINQ["q* = q_min<br/>预算不足，最小推进"]
    DELTA -->|"Δ ≥ 0"| ROOT["q* = floor((−B+√Δ)/2A)"]
    MINQ --> CLAMP["q_final = clamp(q*, q_min,<br/>min(32768, L−c))"]
    ROOT --> CLAMP
    CLAMP --> EXEC["③ 执行该 chunk"]
    EXEC --> UPD["④ c ← c + q_final<br/>b_i ← b_i + (P_i − A_i)"]
    UPD --> MORE{"队列还有请求<br/>且 b_i ≥ 最小可用预算?"}
    MORE -->|"是"| PULLN["下一轮本地拉取"]
    PULLN --> ARN["下一步的 all-reduce MIN<br/>可在步尾异步发起，与计算重叠"]
    ARN --> MORE2["下一步执行"]
    MORE -->|"否"| END["本轮结束"]
```

#### 数值稳定性要点 **【工程推演】**

- **浮点误差方向**：`floor` 之后必须做 `cost(q_final, c) ≤ C_step` 的回代校验；若略微超预算，则 `q_final -= 1` 重试。
- **Δ 接近 0**：改用 `q = −B/(2A)`（顶点公式）以避免求根公式的有效位损失。
- **A 接近 0**：方程退化为一次，`q = (C_step − e·c − f)/(b·c + d)`。
- **q_min 死锁防护**：必须保证每步至少推进 `q_min` 个 token，避免“预算太小 → q=0 → 下轮预算更小”的永久停滞。

#### 为什么必须先对齐再反解

DP 组内部存在同步点（AllGather / ReduceScatter，或 MoE 的 dispatch / combine），**组步长由最慢 rank 决定**。若各 rank 先按自己的预算走：

```text
rank2 用 1.4ms 算完 → 在同步点空等
rank1 用 8.7ms 算完 → 全组被拖住 8.7ms
rank2 的等待时间 = 8.7 − 1.4 = 7.3ms，纯浪费
```

步首对齐后，全组按 `C_step = 1.4ms` 反解并执行，同步气泡在代价模型误差较小时接近零；代价是预算较宽裕的 rank 本步少算，工作量后移。

```mermaid
flowchart LR
    subgraph BEFORE["步首 · 拉取预扣后的各 rank 剩余预算"]
        R0["rank0: 3.2 ms"]
        R1["rank1: 8.7 ms"]
        R2["rank2: 1.4 ms"]
        R3["rank3: 5.1 ms"]
    end
    BEFORE --> AR["① all-reduce MIN（步首）"]
    AR --> AFTER["C_step = 1.4 ms（全组同值）"]
    AFTER --> EX["② 各 rank 按 C_step 反解各自 q_i<br/>③ 同步执行，同步结束"]
    EX --> FIX["④ 修正 b_i ← b_i + (P_i − A_i)"]
    FIX -. "步尾异步发起，服务下一步" .-> ARN["下一步的 all-reduce MIN"]
```

**实现注意**：MIN 归约应走 NVLink / 高速互联。可以在上一步尾部异步发起，使本步步首只需等待结果；这条虚线表示**下一步的归约**，不是“本步执行后再对本步做对齐”。若不做重叠，则退化为步首同步发起，归约延迟会暴露在关键路径上。

一个正式步内若连续执行多个 chunk，步首只做一次 `all-reduce(MIN)`；后续 chunk 使用 `C_step − 本步已耗预测` 递减，不再重复归约。若各 rank 的 chunk 数或集体调用次数不一致，会造成同步错配。

---

## 5. Decode Load Balancer

### 5.1 与 Prefill 的本质差异

Decode 每步只产 1 个 token，计算量极小，**瓶颈从算力转移到显存带宽与 KV 缓存容量**。因此以算力配额为度量不再适用，需要换维度。

### 5.2 双维度度量

| 维度 | 决定的开销 | 单维度均衡的失效模式 |
|---|---|---|
| **请求数 `R`** | 每步 batch size → kernel 调度效率、GEMM 规模、CUDA graph 复用 | 只按 R 分：可能把 10 个 128K 请求塞进一张卡，显存带宽打爆 |
| **总 KV 长度 `K`** | attention 部分的开销 → 显存带宽压力、KV 容量占用 | 只按 K 分：可能给某卡塞 200 个短请求，batch 维度爆炸、调度开销压倒计算 |

两个维度必须同时考虑，因为它们的组合决定真实耗时，而二者在请求间是解耦的：短请求可以高并发，长请求通常低并发。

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

启发式的内在逻辑：

- **短请求 → (R 低, K 高) 的卡**：短请求 KV 增量小，在 K 维度上不添乱，在 R 维度上把这张卡补平。
- **长请求 → (K 低) 的卡**：长请求会持续吃 KV 容量且注意力开销随长度增长，必须留给容量余量最大的卡。

该启发式必须配合 KV 容量硬水位：短请求偏好高 KV 卡会继续抬高该卡的 K，水位之外应拒绝、换出或降级。

### 5.4 打分函数 **【工程推演】**

一个满足上述语义的可实现形式是归一化加权距离：

```text
score(gpu, req) = w_R · (R_gpu + 1 − α·is_short(req)) / R_max
                + w_K · (K_gpu + L_req) / K_max

选择 argmin score
```

其中 `is_short` 项实现“短请求偏好低并发卡”，`(K_gpu + L_req)` 项实现“长请求避开高 KV 卡”，`w_R / w_K` 按实测的 batch 维度与注意力维度耗时占比标定。

---

## 6. Vision Encoder Load Balancer

### 6.1 为什么单独设池

视觉编码的负载特征与前两段都不同：

- 代价由**图像分辨率**决定，与 token 数无关；
- **不可 chunk 拆分**——一次 ViT 前向是原子操作；
- 代价在路由时刻可直接由 patch 数算出。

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

**L1 — 机器粒度随机选择**：预填充机器随机挑一台 VE 机器。视觉编码请求数量大、单个代价小，随机分配在统计意义下通常足够均衡；随机选择也无状态，避免维护过期全局负载表。

**L2 — 机内按 patch 数精确最少载**：

```text
P(img) = (width / patch_size) × (height / patch_size)

target_gpu = argmin_{g ∈ machine} in_flight_patches(g)
```

机内状态是单机局部状态，读取成本低，因此可采用精确的 least-loaded。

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

    C->>GW: 请求（prompt + 可选图像）
    alt 含图像
        GW->>VE: 随机选机
        VE->>VE: 算 P=(w/p)×(h/p)
        VE->>VE: 机内选 in-flight patch 最少的 GPU
        VE-->>GW: embedding
    end
    GW->>GW: 计算 L，判定桶 B
    GW->>PQ: 入 Bucket B 队列

    loop 本地拉取循环
        PE->>PQ: 查询队首预测耗时 p_r
        alt b_i ≥ p_r
            PQ-->>PE: 派发请求
            PE->>PE: b_i −= p_r；P_i += p_r（本地预扣）
        else 装不下
            PQ-->>PE: 空，关闭本批
        end
    end

    PE->>PE: ① all-reduce MIN：C_step = min_i b_i
    PE->>PE: ② 解 cost(q,c)=C_step → q_final
    PE->>PE: ③ 执行 chunk，推进 q_final
    PE->>PE: ④ b_i += (P_i − A_i)

    PE->>PE: prefill 完成，产出 KV
    PE->>DLB: KV 迁移 + (R, K) 画像
    DLB->>DLB: 短→(R低,K高) / 长→(K低)
    DLB->>DE: 落卡
    DE-->>C: 流式 token 输出

    Note over PE: 周期末上报 D_b
    DLB->>DLB: 下一周期按 D_b/ΣD 重划 N_b
```

### 状态同步清单

| 状态 | 生产者 | 消费者 | 同步方式 | 一致性要求 |
|---|---|---|---|---|
| `D_b`（桶配额需求） | Prefill engine | 重划控制器 | 周期上报聚合 | **允许滞后一轮**（设计如此） |
| `b_i`（本地剩余预算） | Prefill engine 自身 | 自身 + 本地拉取调度 | 本地 | 强一致（单写者） |
| `C_step`（统一步预算） | DP 组 | 组内 rank | all-reduce MIN | 强一致（每正式步同步） |
| `P_i, A_i` | Prefill engine 自身 | 自身步末修正 | 本地 | 强一致；步末清零 |
| `(R, K)` | Decode GPU | Decode LB | 周期上报 / 事件驱动 | 最终一致，容忍过期 |
| `in_flight_patches` | VE GPU | 机内调度器 | 原子计数 | 强一致（单机内） |
| `load_rank` | DP rank | 组内调度 | 本地 / 组内广播 | 强一致 |

一致性要求是分层的：跨机 `(R, K)` 通常容忍最终一致；组内 `C_step` 必须在反解和执行前达到一致。

---

## 8. 数值算例

### 8.1 算例 A：动态 chunk 反解

**设定**（数值仅用于展示机制，非真实 profiling 结果）：

```text
a = 3.0e-6 ns/token²      b = 2.0e-6 ns/token²
d = 4.0e-3 ns/token       e = 2.0e-3 ns/token
f = 5.0e5 ns（≈0.5 ms 固定开销）
C_step = 20,000,000 ns（20 ms）    c = 32,768
```

```text
A = a              = 3.0e-6
B = b·c + d        = 0.069536
C = e·c + f − C_step
  = 65.536 + 500,000 − 20,000,000 = −19,434,434

Δ = B² − 4AC ≈ 233.218
√Δ ≈ 15.2715
q* ≈ 2,533,667
```

结果远超 32,768，说明在此设定下 token 硬上限是活跃约束：

```text
q_final = min(2,533,667, 32,768) = 32,768
```

动态反解的价值主要体现为兜底：硬件更慢、预算更紧或前缀极长时，自动收缩 `q`，降低打穿 SLO 的风险。

### 8.2 算例 B：all-reduce MIN 的收益

```text
步首、all-reduce 前的本地剩余预算：
rank0 3.2 ms，rank1 8.7 ms，rank2 1.4 ms，rank3 5.1 ms
C_step = min(...) = 1.4 ms
```

| 策略 | 组步长 | rank2 空闲 | rank1 空闲 |
|---|---|---|---|
| 各 rank 用自己预算（不对齐） | 8.7 ms（由 rank1 决定） | 7.3 ms | 0 |
| 步首 all-reduce MIN（C_step=1.4ms） | 1.4 ms | 0 | 0 |

在代价模型误差较小、组内确有同步点的前提下，单步可减少约 **7.3 ms** 同步等待。被 MIN 削掉的宽裕预算是后移而不是消失：对应 rank 本步少算的工作进入后续步骤。

### 8.3 算例 C：桶间引擎重划

某周期末观测到的配额需求：

```text
D_0 = 120 ms    D_1 = 300 ms    D_2 = 380 ms    D_3 = 200 ms
D_total = 1000 ms      N_total = 20 台
```

```text
N_0 = round(20 × 0.12) = 2      （下限约束：≥1 ✓）
N_1 = round(20 × 0.30) = 6
N_2 = round(20 × 0.38) = 8
N_3 = round(20 × 0.20) = 4
```

若上一周期为 `(3, 6, 7, 4)`，则 Bucket 0 需减 1 台、Bucket 2 需加 1 台。若设定 `Δ_min = 2`，则 `|3−2| = 1 < 2`，本周期不执行迁移。

### 8.4 算例 D：Vision patch 数与负载均衡

```text
图像 A: 3840 × 2160, patch_size = 14 → (274) × (154) = 42,196 patches
图像 B: 1920 × 1080, patch_size = 14 → (137) × (77)  = 10,549 patches
图像 C:  720 × 1280, patch_size = 14 → (51) × (91)   = 4,641 patches
```

同一张机器内三张卡的在途负载为：

```text
GPU0: 42,196   GPU1: 4,641   GPU2: 0
→ 选 GPU2（argmin）
→ 路由后 GPU2 = 10,549
```

---

## 9. 附录：关键伪代码汇总

### A. Prefill 主循环（顺序修正版）

```python
def prefill_engine_loop(engine, buckets):
    while running:
        # ---- 阶段一：本地拉取（不通信）----
        batch, P_i = [], 0
        b_i = engine.remaining_quota                      # rank i 的本地剩余预算

        while True:
            req = buckets[engine.bucket].queue.peek_first_fit_or_none()
            if req is None:
                break

            p_r = cost_model.predict(req.remain_tokens, req.prefix_len)
            if b_i < p_r:
                break                                     # 装不下，关闭本批

            buckets[engine.bucket].queue.pop_front()
            rank = min(engine.dp_ranks, key=lambda x: x.load_rank)
            rank.assign(req)

            # 拉取时按预测值预扣；此处绝不调用 all-reduce
            b_i -= p_r
            P_i += p_r
            rank.load_rank += p_r
            batch.append(req)

        if not batch:
            engine.idle_tick()
            continue

        # ---- 阶段二：正式步，先对齐、后反解、再执行、末修正 ----
        # ① 步首对齐；若上一步尾已异步发起，这里只需 wait
        if engine.ar_preposted:
            C_step = engine.dp_group.wait_aligned_quota()
        else:
            C_step = all_reduce_min(engine.dp_group, b_i)
        engine.ar_preposted = False

        A_i = 0
        consumed = 0

        while batch and C_step - consumed >= MIN_USEFUL_BUDGET:
            seq = batch[0]
            c = seq.prefix_len
            quota = C_step - consumed

            # ② 用全组统一的 C_step 反解自己的 q
            q = solve_q(quota, c)                         # 含 Δ 判支、回代校验、clamp

            # ③ 整组同步执行
            actual_ns = seq.execute_chunk(q)
            A_i += actual_ns
            consumed += cost_model.eval(q, c)

            seq.prefix_len += q
            if seq.done:
                rank.load_rank -= cost_model.eval(q, c)
                batch.pop(0)

        # ④ 执行后按 predicted − actual 修正
        engine.remaining_quota = max(b_i + (P_i - A_i), -engine.Q_b)

        engine.report_bucket_demand()

        # 可选优化：在步尾异步发起下一步 MIN；它服务下一步，不是本步回边
        engine.dp_group.aligned_quota = all_reduce_min_async(
            engine.dp_group,
            engine.remaining_quota,
        )
        engine.ar_preposted = True


def solve_q(quota, c):
    A = cost_model.a
    B = cost_model.b * c + cost_model.d
    C = cost_model.e * c + cost_model.f - quota

    if A > 1e-12:
        disc = B * B - 4 * A * C
        if disc < 0:
            q = Q_MIN
        elif abs(disc) < 1e-9 * B * B:
            q = int(-B / (2 * A))
        else:
            q = int((-B + math.sqrt(disc)) / (2 * A))
    else:
        q = int((quota - cost_model.e * c - cost_model.f) / (cost_model.b * c + cost_model.d))

    q = min(max(q, Q_MIN), min(C_BUDGET, seq_total_len(c) - c))
    while q > Q_MIN and cost_model.eval(q, c) > quota:
        q -= 1
    return q
```

关键变化有三点：

1. `all_reduce_min` 从 chunk 循环内移动到正式步首，每步恰好一次。
2. `remaining_quota` 不是“执行后直接减 actual”，而是“拉取减 predict、步末加回 `P−A`”。
3. 步尾异步归约只是下一步对齐的重叠优化；逻辑顺序仍是“下一步先 MIN，后反解”。

### B. 桶间引擎重划

```python
def rebalance_engines(buckets, engines, cooldown, delta_min):
    if cooldown.active:
        return
    D = {b: buckets[b].demand_last_round for b in buckets}
    total = sum(D.values()) or 1
    N_total = len(engines)

    new_N = {b: max(1, round(N_total * D[b] / total)) for b in buckets}
    new_N = fix_sum_constraint(new_N, N_total)

    for b in buckets:
        diff = new_N[b] - len(buckets[b].engines)
        if abs(diff) < delta_min:
            continue
        if diff > 0:
            migrate(engines_from_oversized_buckets(diff), to=buckets[b])
        else:
            migrate(buckets[b].engines[:(-diff)], to=most_needed_bucket())
            buckets[b].engines = buckets[b].engines[(-diff):]

    cooldown.reset()
```

### C. Decode 二维启发式路由

```python
def route_decode(req, decode_gpus, w_R=0.5, w_K=0.5):
    R_max = max(g.R for g in decode_gpus) or 1
    K_max = max(g.K for g in decode_gpus) or 1
    is_short = req.length < SHORT_THRESHOLD

    def score(g):
        r_term = (g.R + 1 - (0.8 if is_short else 0.0)) / R_max
        k_term = (g.K + req.length) / K_max
        return w_R * r_term + w_K * k_term

    candidates = [g for g in decode_gpus if g.K + req.length < g.KV_HARD_WATERMARK]
    if not candidates:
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
    return (img.width // PATCH) * (img.height // PATCH)

def route_vision(img, ve_machines):
    P = patches_of(img)
    machine = random.choice(healthy(ve_machines))            # L1：随机，无状态
    gpu = min(machine.gpus, key=lambda g: g.in_flight)       # L2：机内精确 least-loaded

    try:
        gpu.in_flight += P
        emb = gpu.vit_encode(img)                            # 原子操作，不可 chunk
        return emb
    finally:
        gpu.in_flight -= P
```