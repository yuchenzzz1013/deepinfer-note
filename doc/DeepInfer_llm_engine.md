`step()` 提交本步 GPU 计算后就返回，结果由 worker 回调处理。所以调度是**两条错开的线**：

**第 N 步：先回收第 N−1 步的结果 → 调度并提交第 N 步 → 第 N 步结果在回调里处理。**

```mermaid
flowchart LR
    subgraph S[第 N 步 step]
        A1[回收上一步] --> A2[调度 schedule]
        A2 --> A3[提交 execute_model_step]
    end
    subgraph C[worker 回调]
        B1[pre_sampler_sync] --> B2[post_process 消费结果]
    end
    A3 -->|稍后触发| B1
    B2 -.作为下步的 A1.-> A1
```
请求经 `add_request` 校验后进入调度器等待队列（`Sequence` 登记，不碰块分配）。

每一步 `scheduler.schedule(sequence_metadata_pool)` 决定本步跑谁：

- **预填充（prompt_run）**：新请求的首段，算 KV；
- **解码（decode）**：已在处理中的请求，每步吐一个或多个 token。

一个 step 只属一种相位，由 `scheduler_outputs.prompt_run` 标记。

```mermaid
flowchart TD
    R[回收上一步挂账] --> SC[schedule 选出本步序列]
    SC --> CL[提交状态克隆/清零 · 挂账]
    CL --> PH{预填充步?}
    PH -- 是 --> G[最后一个分块做结构化输出闸门]
    PH -- 否 --> CP[按需拷贝序列状态]
    G --> EX[提交 execute_model_step]
    CP --> EX
    EX --> RT[输出挂账 · 返回]
```

| # | 步骤 | 要点 |
|---|---|---|
| 1 | 回收上一步 | 释放上一步的元数据、输出、引脚——**延后一轮释放** |
| 2 | `schedule` | 选出本步序列；需克隆/清零状态时提交 GPU 并挂账 |
| 3 | 相位分支 | 预填充：末分块做结构化输出闸门；解码：按需拷贝状态 |
| 4 | 提交执行 | `execute_model_step` 交给 worker |
| 5 | 挂账返回 | 输出交给延后回收器，下一步开头才回收 |

worker 算完后依次触发两个钩子：

**`pre_sampler_sync`（采样前）**：释放上一步挂账 → 保存 KV → 泵结构化输出构建 → 结束请求走 `finalize_seq`。

**`post_process`（采样后）**：补齐 nextn → 更新多 token 预测信息 → `scheduler.process_outputs` 消费结果、推进请求状态、组装对外输出 → 刚消费完的元数据**挂账**，等下一步回收。

- **资源延后一轮释放**：调度和提交时产生的资源不当步回收，而是挂到下一步的 `pre_sampler_sync` 开头，与 GPU 计算重叠。
- **预填充与解码的差异**只在相位分支（第三节第 3 步）和回调里保存 KV 的时机，主线共用同一套调度。
