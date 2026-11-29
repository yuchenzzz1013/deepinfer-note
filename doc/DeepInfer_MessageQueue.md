# MessageQueue / ShmRingBuffer 设计分析

> 分析对象：单文件 `message_queue.py`（DeepInfer，派生自 vLLM）
> 定位：**一写多读（single-writer / multi-reader）的跨进程、跨节点对象广播队列**
> 本文只讲设计：它解决什么问题、怎么分层、为什么这样设计、代价是什么。

---

## 1. 问题与核心思路

分布式推理里，**一个 writer（调度进程）要把同一个 Python 对象广播给 N 个 reader（worker），reader 可能同机、可能跨节点**。朴素做法「每个 reader 各发一次」带来重复序列化、重复拷贝、多次系统调用。

设计思路：**序列化只做一次，按 reader 位置 × 对象大小分流——同机小对象走零拷贝共享内存快路径，大对象与跨节点退到 ZMQ pub-sub。**

敢用「无锁」的三个前提：

- 只有一个 writer，多个 reader；
- chunk 最大尺寸、最大槽数、reader 数量初始化时全部已知；
- 每个 flag 只有一个角色负责 0→1、只有一个角色负责 1→0。

---

## 2. 整体架构：三级投递通道

writer 序列化一次后，按下面三路投递：

| reader | 对象大小 | 通道 | 机制 |
|---|---|---|---|
| 本地 | 小（放得进 chunk） | 共享内存 ring buffer | 零拷贝快路径 |
| 本地 | 大（overflow） | 本地 XPUB/SUB | `tcp://127.0.0.1` |
| 远程 | 任意 | 远程 XPUB/SUB | `tcp://connect_ip` |

```mermaid
flowchart LR
    subgraph W["Writer"]
        ENQ["enqueue（序列化一次）"]
        ENQ -->|"本地小对象"| BUF["ShmRingBuffer"]
        ENQ -->|"本地大对象 overflow"| LPUB["local XPUB"]
        ENQ -->|"远程"| RPUB["remote XPUB"]
    end
    BUF -. "共享内存 零拷贝" .-> LR["Local Reader"]
    LPUB ==> LR
    RPUB ==> RR["Remote Reader"]
```

两个设计决策：

- **本地也保留 ZMQ socket**：共享内存块定长，放不下的大对象用 `overflow` 标志退到本地 XPUB/SUB，本地通道是「共享内存快路径 + ZMQ 兜底」的组合。
- **用 XPUB 而非 PUB**：XPUB 能上抛订阅通知，让 writer 感知 reader 就绪，配合握手消除启动竞态（`XPUB_VERBOSE` 保证每次订阅都上抛，否则只上报第一次）。

---

## 3. ShmRingBuffer：共享内存布局

一整块连续共享内存，前半段存数据、后半段存元数据，全部定长、靠算术定位，运行时无分配、无指针追逐。

| 区域 | 内容 | 大小 | 起始偏移 |
|---|---|---|---|
| DATA | 数据区 | `max_chunks × max_chunk_bytes` | `0` |
| META | 元数据区 | `max_chunks × (1 + n_reader)` 字节 | `max_chunk_bytes × max_chunks` |

总大小 `total_bytes = (max_chunk_bytes + metadata_size) × max_chunks`，其中 `metadata_size = 1 + n_reader`。

**每块的元数据 `meta[i]` 是一组单字节 flag**：第 0 字节是 `written_flag`，其后每字节对应一个 reader 的已读标志。

| flag | 谁置 1 | 谁清 0 | 含义 |
|---|---|---|---|
| `written_flag` | writer 写完 | writer 覆盖前 | 该块数据是否已写好 |
| `reader_k_flag` | 第 k 个 reader 读完 | writer 覆盖前 | 第 k 个 reader 是否已读 |

跨进程共享靠 pickle 只传句柄（尺寸参数 + 共享内存名字），reader 用 `name` 打开同一段，而非重建。

---

## 4. 无锁同步：flag 状态机设计

只看 `written + 全部 reader flags` 的组合，一块 meta 有四种语义状态：

| 状态 | flag 形态 | 可读 | 可写 |
|---|---|---|---|
| Unwritten | `0???…` | ✗ | ✓ |
| Fresh | `1000…` | ✓ | ✗ |
| Partial | `1???…`（非全 1） | ✓（未读者） | ✗ |
| Drained | `1111…` | ✗ | ✓ |

```mermaid
stateDiagram-v2
    [*] --> Unwritten
    Unwritten --> Fresh: writer 写完置 written=1
    Fresh --> Partial: 某 reader 置自己的位
    Partial --> Drained: 其余 reader 逐个置位
    Drained --> Unwritten: writer 先清 reader 位、再清 written
```

- **writer 协议**：只找「未写」或「全部读完」的块；写前先清 `written`，写完**先清全部 reader 位、再置 `written`**。
- **reader 协议**：只找「已写且自己没读过」的块；读完**只把自己的位从 0 置 1**，绝不碰 `written` 和别人的位。

> ⚠️ **顺序即正确性**：writer 收尾必须先清 reader 位、再置 written。若反序，会短暂出现 `1???` 中间态，reader 可能误判「刚写完可读」而读到未初始化内容。源码 `NOTE: the order is important here` 正是强调这一点。

**为什么不需要锁**：每个 flag 只有一个角色做 0→1、writer 覆盖前统一清 0、单字节读写在主流架构上原子不撕裂；即便判断时读到旧值，最坏只是多自旋一轮，不破坏一致性。这是「无锁而非少锁」的核心。

---

## 5. 启动握手与跨进程生命周期

**握手**：PUB-SUB 固有坑是 subscribe 异步生效，writer 若在 reader 订阅完成前发送会永久丢消息。设计上用 XPUB 的订阅上抛能力做一次显式集合握手：

```mermaid
sequenceDiagram
    participant W as Writer (XPUB)
    participant R as Readers (SUB)
    R->>W: connect + SUBSCRIBE（订阅通知）
    Note over W: 收齐本地 + 远程全部订阅
    W->>R: send READY
    Note over R: 收到 READY 后通道确认可用
```

writer 阻塞等齐所有订阅通知，再回一个 `READY`；reader 收到 `READY` 才认为通道可用。这是集合操作，所有进程都要参与，否则握手不闭合。

**跨进程传递与生命周期**：

- `ShmRingBuffer` 序列化只传句柄；`MessageQueue` 用 `Handle` + torch `broadcast_object_list` 把句柄从 writer rank 广播给全组；
- 只有创建者（`is_creator`）负责 `unlink`，其他进程只 `close`；
- 规避一个真实 CPython bug：非创建者进程 `open` 共享内存时 `resource_tracker` 会误追踪该段，退出报 spurious warning 或提前 unlink，设计上用 monkey-patch 把 `register` 变空操作绕过（StackOverflow `#62748654`）。
